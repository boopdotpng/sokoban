"""CPU checks for live-board DRC, recurrent PPO and the run/viewer contracts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.eval_drc import score
from soko.env import ROOT, SokobanEnv
from zero.drc import DRC, FORWARD, INVERSE, augment, load_drc, transform
from zero.train_drc import Rollout, _grad_step, gae, replay, teacher_targets


def symmetry():
    rows = ["##########", "#        #", "#   .    #", "#   $    #", "#   @    #",
            "#  #     #", "#        #", "#        #", "#        #", "##########"]
    env = SokobanEnv(64)
    env.add_level(rows)
    for s in range(8):
        env.add_level(["".join(r) for r in transform(np.array(list(map(list, rows))), s)])
    sym = np.repeat(np.arange(8), 4)
    act = np.tile(np.arange(4), 8)
    env.reset(np.arange(64), np.r_[np.zeros(32), sym+1])
    original = INVERSE[sym, act]
    np.testing.assert_array_equal(FORWARD[sym, original], act)
    env.step(np.r_[original, act])
    np.testing.assert_array_equal(augment(env.obs[:32], sym), env.obs[32:])


@torch.no_grad()
def architecture():
    model = DRC()
    count = sum(p.numel() for p in model.parameters())
    assert count == 352837
    for cell in model.cells:
        assert (cell.gates.bias[32:64] == 1).all()
    obs = torch.zeros(4, 10, 10, dtype=torch.uint8)
    obs[:, 5, 2] = 8
    logits, v, state = model(obs)
    assert logits.shape == (4, 4) and v.shape == (4,)
    assert len(state) == 6 and all(x.shape == (4, 32, 10, 10) for x in state)
    assert not torch.allclose(v, model(obs, init_ticks=1)[1])
    assert not torch.allclose(model(obs, state)[0], logits)
    first = torch.tensor([True, False, False, True])
    for init, ticks in [(8, 3), (1, 4), (3, 3)]:
        z, val, out = model(obs, state, first, init_ticks=init, ticks=ticks)
        model.init_ticks, model.ticks = init, ticks
        sz, sval, sout = model.step_static(obs, state, first)
        for x, y in zip((z, val, *out), (sz, sval, *sout)):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)
        for mask, memory, n in [(first, None, init), (~first, state, ticks)]:
            ref, value, hidden = model(obs, memory, ticks=n, init_ticks=n)
            for x, y in zip((z, val, *out), (ref, value, *hidden)):
                torch.testing.assert_close(x[mask], y[mask], atol=1e-6, rtol=1e-5)
    model.init_ticks, model.ticks = 8, 3
    print(f"DRC: {count:,} parameters, mixed ticks and resets OK")


@torch.no_grad()
def compressed():
    variants = [(DRC(tied=True), 127237), (DRC(tied=True, separable=True, head_dim=64), 23269),
                (DRC(24, 1, separable=True, head_dim=48), 13613),
                (DRC(8, 2, separable=True, head_dim=32), None)]
    for model, count in variants:
        assert len(model.cells) == (1 if model.tied else model.layers)
        if count:
            assert sum(p.numel() for p in model.parameters()) == count
        if model.separable:
            w = model.width
            assert (model.cells[0].pw.bias[w:2*w] == 1).all()
        for h, w in [(12, 12), (14, 14), (12, 14)]:
            obs = torch.randint(16, (2, h, w), dtype=torch.uint8)
            state = None
            for first in (torch.tensor([True, True]), torch.tensor([False, True])):
                output = model(obs, state, first)
                torch.testing.assert_close(output, model.step_static(obs, state, first))
                state = output[2]
                assert len(state) == 2*model.layers
                assert all(x.shape == (2, model.width, h, w) for x in state)
    legacy = Path(ROOT, "weights/drc/unfiltered/model.pt")
    if legacy.exists():
        model, _, _ = load_drc(legacy, "cpu")
        assert not model.tied and not model.separable and model.head_dim == 128
        assert model(obs)[0].isfinite().all()


def optimality():
    env = SokobanEnv(1, h=3, w=5)
    env.add_level(["#####", "#@$.#", "#####"])
    env.reset([0], [0])
    env.step([3])
    cache = {}
    with patch.object(env, "solve", wraps=env.solve) as solve:
        for _ in range(2):
            row = score(env, range(1), cache)
            assert row["exact_opt"] == row["move_ratio"] == 1 and row["move_gap"] == 0
        solve.assert_called_once_with(0)


def recurrence():
    args = SimpleNamespace(envs=8, unroll=7, max_steps=3, deadlock_penalty=0., train_files=1,
                           end_on_deadlock=True, device="cpu", augment=True, bf16=False)
    model = DRC(8, 2, 1, 3)
    rng = np.random.default_rng(41)
    with patch.object(SokobanEnv, "solve", side_effect=AssertionError("solver in rollout")):
        runner = Rollout(args, "boxes1", rng)
        runner.collect(model)
        restored = Rollout(args, "boxes1", rng, runner.snapshot())
        np.testing.assert_array_equal(runner.env.obs, restored.env.obs)
        np.testing.assert_array_equal(runner.env.steps, restored.env.steps)
        b = runner.collect(model)
    assert b.first[1:].any() and b.timeout.any()
    np.testing.assert_array_equal(b.first[1:], (b.terminal | b.timeout)[:-1].numpy())
    for ids in np.split(rng.permutation(args.envs), 2):
        lp, value, _ = replay(model, b, ids)
        torch.testing.assert_close(lp, b.old[:, ids], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(value, b.value[:, ids], atol=1e-6, rtol=1e-6)
        (lp + value).mean().backward()
    assert model.encoder[0].weight.grad.abs().sum() > 0


def static_update():
    student = DRC(8, 3, 1, 2, tied=True, separable=True, head_dim=32)
    teacher = DRC(8, 1, 1, 2)
    batch = SimpleNamespace(obs=torch.randint(16, (3, 2, 10, 10), dtype=torch.uint8),
                            first=np.array([[True, True], [False, False], [True, False]]))
    teacher_targets(teacher, batch, None)
    assert not batch.teacher_probs.requires_grad and batch.teacher_probs.dtype == torch.float32
    torch.testing.assert_close(batch.teacher_probs.sum(-1), torch.ones(3, 2))
    first = torch.from_numpy(batch.first)
    state = (torch.zeros(2, 8, 10, 10),) * 6
    inputs = (student, state, False, .01, list(student.cells), batch.obs, first,
              torch.zeros(3, 2, dtype=torch.long), *torch.zeros(3, 3, 2))
    plain = _grad_step(*inputs)
    distilled = _grad_step(*inputs, batch.teacher_probs, torch.tensor(.5))
    assert distilled[0] > plain[0] and student.cells[0].dw.weight.grad.abs().sum() > 0
    torch.testing.assert_close(_grad_step(*inputs, batch.teacher_probs, torch.tensor(0.)), plain)


def advantages():
    # First row: solve, deadlock, time limit, ordinary move. Last row bootstraps.
    reward = torch.tensor([[11., -1., 1., 1.], [2., 2., 2., 2.]])
    value = torch.tensor([[1., 1., 1., 1.], [4., 4., 4., 4.]])
    terminal = torch.tensor([[True, True, False, False], [False]*4])
    timeout = torch.tensor([[False, False, True, False], [False]*4])
    adv = gae(reward, value, torch.full((4,), 6.), terminal, timeout, torch.full_like(value, 8.), .5, .5)
    torch.testing.assert_close(adv, torch.tensor([[10., -2., 4., 2.25], [1.]*4]))


def smoke():
    def run(*cmd):
        return subprocess.check_output(cmd, cwd=ROOT, text=True)

    with tempfile.TemporaryDirectory(dir=Path(ROOT) / "runs") as tmp:
        path = Path(tmp)
        cmd = [sys.executable, "-m", "zero.train_drc", "--device", "cpu", "--run", path.name]
        options = "--envs 4 --max-steps 3 --hard-max-steps 3 --unroll 5 --epochs 1 --minibatches 2 --eval-every 1 --eval-n 4 --hard-eval-n 4 --width 8 --layers 1 --train-files 1".split()
        run(*cmd, *options, "--iters", "1")
        legacy = torch.load(path / "model.pt", weights_only=True)
        for key in ("tied", "separable", "head_dim", "teacher", "distill_coef", "distill_decay"):
            legacy["args"].pop(key)
        torch.save(legacy, path / "model.pt")
        run(*cmd, "--resume", "--iters", "2")
        rows = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
        assert rows[0]["config"] == "drc" and rows[0]["args"]["iters"] == 2
        assert [x["iter"] for x in rows if "loss" in x] == [1, 2]
        assert {"hard", "greedy", "distant_tv", "distant"} <= rows[-1]["eval"].keys()
        episodes = [json.loads(x) for x in (path / "episodes.jsonl").read_text().splitlines()]
        assert len(episodes) == 8 and all(x["level"] and 0 < len(x["actions"]) <= 3 for x in episodes)
        screen = run("./watch.sh", path.name, "local", "--once")
        assert all(x in screen for x in ("DRC", "COMPLETE", "Distant", "moves/s"))
        result = run(*cmd, "--eval-only", "best", "--eval-ticks", "1,4")
        assert [json.loads(x)["ticks"] for x in result.splitlines()] == [1, 4]
        saved = torch.load(path / "model.pt", weights_only=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as other:
            run(*cmd[:-1], Path(other).name, *options, "--iters", "2")
            continuous = torch.load(Path(other) / "model.pt", weights_only=True)
        torch.testing.assert_close(saved["model"], continuous["model"], atol=0, rtol=0)
        torch.testing.assert_close(saved["rollout"], continuous["rollout"], atol=0, rtol=0)

        tiny = [*options, "--layers", "3", "--tied", "--separable", "--head-dim", "32"]
        for distill in (False, True):
            with tempfile.TemporaryDirectory(dir=path.parent) as other:
                teacher = ["--teacher", path / "best.pt"] if distill else []
                run(*cmd[:-1], Path(other).name, *tiny, *teacher, "--iters", "2")
                ck = torch.load(Path(other) / "model.pt", weights_only=True)
                assert len(ck["rollout"]["state"]) == 6
                if distill:
                    assert len(ck["teacher_state"]) == 2
                    rows = [json.loads(x) for x in (Path(other) / "metrics.jsonl").read_text().splitlines()]
                    assert [x["distill_coef"] for x in rows if "loss" in x] == [.5, 0.]

        waves, report = path / "waves.jsonl", path / "report.json"
        run(sys.executable, "scripts/eval_drc.py", path / "best.pt", "--ticks", "1,2", "--init-ticks", "3",
            "--splits", "valid,hard", "--n", "2", "--large-boards", "--large-n", "2", "--max-steps", "3",
            "--hard-max-steps", "3", "--export-waves", waves, "--wave-levels", "1", "--trace", "--json", report)
        results = json.loads(report.read_text())["results"]
        assert len(results) == 8 and {r["split"] for r in results} == {"valid", "hard", "large-12", "large-14"}
        assert all({"move_gap", "exact_opt", "move_ratio", "distant", "distant_tv"} <= r.keys() for r in results)
        episodes = [json.loads(x) for x in waves.read_text().splitlines()]
        assert len(episodes) == 2
        for row in episodes:
            n = len(row["actions"])
            assert 0 < n <= 3 and np.shape(row["probs"]) == (n, 4)
            assert all(np.shape(v) == (n, 10, 10) for v in row["overlays"].values())
            assert len(row["initial_h_norm"]) == 3
            assert row["initial_h_norm"][-1] == row["overlays"]["h_norm"][0]


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(2)
    Path(ROOT, "runs").mkdir(exist_ok=True)
    symmetry()
    architecture()
    compressed()
    optimality()
    recurrence()
    static_update()
    advantages()
    smoke()
    print("D4, replay, GAE, training, resume, tick sweep and watch OK")
