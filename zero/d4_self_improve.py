"""D4 Shortest-Win Self-Improvement (zero external solver, zero tree search).

Runs the current DRC across all 8 dihedral symmetries on fresh training boards,
picks the shortest winning trajectory discovered by any orientation, and trains
the network via full-trajectory recurrent imitation across failing/slower
orientations (plus optional randomized tick counts) to compress the 8x D4
repertoire into a single forward pass while bootstrapping D4-8x even higher.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from soko.env import ROOT, SokobanEnv
from zero.drc import CELLS, DRC, FORWARD, INVERSE, architecture, augment
from zero.paired import paired_rooms
from zero.train_drc import environment, parse_schedule


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


@torch.no_grad()
def collect_d4_winners(model, env, level_ids, max_steps, device, bf16, cells_t,
                       *, ticks, init_ticks, temp=0.0):
    """Roll out len(level_ids) boards x 8 D4 symmetries in one GPU batch.

    Returns list of dicts for solved boards:
      obs: uint8 [L, 10, 10] original-frame boards before each winning move
      moves: uint8 [L] original-frame winning actions
      win_syms: list[int] symmetries that solved this board
      fail_syms: list[int] symmetries that failed this board
      best_sym: int shortest winning symmetry
      steps: int winning length L
      max_win_steps: int longest winning length among winners
    """
    B = len(level_ids)
    N = 8 * B
    syms = np.tile(np.arange(8, dtype=np.uint8), B)
    syms_t = torch.as_tensor(syms, device=device, dtype=torch.long)
    env.reset(np.arange(N), np.repeat(level_ids, 8))

    obs_hist = np.empty((max_steps, N, 10, 10), dtype=np.uint8)
    act_hist = np.empty((max_steps, N), dtype=np.uint8)
    state = None
    steps_run = 0
    model.eval()
    raw_buf = torch.empty((N, 10, 10), dtype=torch.uint8, pin_memory=(device == "cuda"))
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        for t in range(max_steps):
            if env.done.all():
                break
            steps_run = t + 1
            obs_hist[t] = env.obs
            if device == "cuda":
                raw_buf.copy_(torch.from_numpy(env.obs))
                raw = raw_buf.to("cuda", non_blocking=True)
                obs_t = raw.view(N, 100).gather(1, cells_t[syms_t]).view(N, 10, 10)
            else:
                obs_t = torch.as_tensor(augment(env.obs, syms), device=device)
            logits, _, state = model(obs_t, state, ticks=ticks, init_ticks=init_ticks)
            if temp > 0:
                act = torch.multinomial((logits / temp).softmax(-1), 1).squeeze(1).cpu().numpy()
            else:
                act = logits.argmax(1).cpu().numpy()
            moves = INVERSE[syms, act]
            act_hist[t] = moves
            env.step(moves)
    model.train()

    solved = env.solved.astype(bool).reshape(B, 8)
    lengths = env.steps.reshape(B, 8)
    # Move-1 diversity: fraction of boards where the 8 orientations disagree on original-frame move 0.
    m0 = act_hist[0].reshape(B, 8)
    move1_div = float((m0 != m0[:, :1]).any(axis=1).mean())
    move1_uniq = float(np.mean([len(set(row.tolist())) for row in m0]))
    winners = []
    n_any = n_all = n_1x = 0
    for b in range(B):
        w = solved[b]
        if w[0]:
            n_1x += 1
        if not w.any():
            continue
        n_any += 1
        if w.all():
            n_all += 1
        win_syms = np.flatnonzero(w).tolist()
        fail_syms = np.flatnonzero(~w).tolist()
        best_s = min(win_syms, key=lambda s: int(lengths[b, s]))
        max_w = max(int(lengths[b, s]) for s in win_syms)
        idx = b * 8 + best_s
        L = int(lengths[b, best_s])
        winners.append(dict(
            obs=obs_hist[:L, idx].copy(),
            moves=act_hist[:L, idx].copy(),
            win_syms=win_syms,
            fail_syms=fail_syms,
            best_sym=best_s,
            steps=L,
            max_win_steps=max_w,
        ))
    stats = dict(
        boards=B,
        solve_1x=n_1x / B,
        solve_d4=n_any / B,
        solve_all8=n_all / B,
        solve_avg=float(solved.mean()),
        d4_gap=(n_any / B) - float(solved.mean()),
        move1_div=move1_div,
        move1_uniq=move1_uniq,
        mean_win_moves=float(np.mean([x["steps"] for x in winners])) if winners else None,
    )
    return winners, stats


def build_training_examples(winners, rng, mode="fail-only", keep_all8=0.25, max_per_board=2):
    """Select (obs_aug, target_act) trajectories.

    - fail-only (A3): train failed orientations toward the shortest winning trajectory
      (preserving successful orientations' diversity), plus light retention on all-win boards.
    - shortest-all (A2): train multiple orientations (including winners) toward the shortest win.
    """
    examples = []
    for w in winners:
        L = w["steps"]
        chosen_syms = []
        if mode == "fail-only":
            if w["fail_syms"]:
                fails = rng.permutation(w["fail_syms"]).tolist()
                chosen_syms.extend(fails[:max_per_board])
            elif rng.random() < keep_all8:
                # Retention sample on its own winning orientation (don't overwrite other winners).
                chosen_syms.append(w["best_sym"])
        elif mode == "shortest-all":
            if w["fail_syms"]:
                fails = rng.permutation(w["fail_syms"]).tolist()
                chosen_syms.extend(fails[:max(1, max_per_board - 1)])
                chosen_syms.append(w["best_sym"])
            elif w["max_win_steps"] > L or rng.random() < keep_all8:
                chosen_syms.extend(rng.choice(8, size=min(max_per_board, 8), replace=False).tolist())
        else:
            raise ValueError(mode)
        for s in chosen_syms:
            syms = np.full(L, s, dtype=np.uint8)
            obs_s = augment(w["obs"], syms) if s else w["obs"]
            act_s = FORWARD[s, w["moves"]].astype(np.int64)
            examples.append((obs_s, act_s))
    return examples


def train_on_examples(model, opt, examples, *, batch_size, chunk_len, label_smoothing,
                      entropy_coef, device, bf16, rng, schedule=None):
    """Chunked BPTT cross-entropy over winning trajectories (padded per batch)."""
    if not examples:
        return dict(examples=0, loss=0.0, acc=0.0, entropy=0.0)
    order = rng.permutation(len(examples))
    losses, accs, ents = [], [], []
    model.train()
    for start in range(0, len(order), batch_size):
        batch = [examples[i] for i in order[start:start + batch_size]]
        B = len(batch)
        max_len = max(len(a) for _, a in batch)
        obs = np.zeros((max_len, B, 10, 10), dtype=np.uint8)
        act = np.full((max_len, B), -100, dtype=np.int64)
        for j, (o, a) in enumerate(batch):
            L = len(a)
            obs[:L, j] = o
            act[:L, j] = a
            # Fill padded frames with valid player cell (last frame) so player readout never NaNs.
            if L < max_len:
                obs[L:, j] = o[-1]
        obs_t = torch.as_tensor(obs, device=device)
        act_t = torch.as_tensor(act, device=device)

        if schedule:
            init_t, mv_t = schedule[int(rng.integers(len(schedule)))]
        else:
            init_t, mv_t = model.init_ticks, model.ticks

        state = None
        for t0 in range(0, max_len, chunk_len):
            t1 = min(max_len, t0 + chunk_len)
            if state is not None:
                state = tuple(x.detach() for x in state)
            with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
                logits = []
                for t in range(t0, t1):
                    first = np.full(B, t == 0, dtype=bool)
                    z, _, state = model(obs_t[t], state, first, ticks=mv_t, init_ticks=init_t)
                    logits.append(z)
                logits = torch.stack(logits)  # [C, B, 4]
                targets = act_t[t0:t1]
                valid = targets != -100
                if not valid.any():
                    continue
                flat_z = logits[valid]
                flat_y = targets[valid]
                ce = F.cross_entropy(flat_z, flat_y, label_smoothing=label_smoothing)
                lp = flat_z.log_softmax(-1)
                ent = -(lp.exp() * lp).sum(-1).mean()
                loss = ce - entropy_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                losses.append(float(ce.item()))
                accs.append(float((flat_z.argmax(-1) == flat_y).float().mean().item()))
                ents.append(float(ent.item()))
    return dict(
        examples=len(examples),
        loss=float(np.mean(losses)) if losses else 0.0,
        acc=float(np.mean(accs)) if accs else 0.0,
        entropy=float(np.mean(ents)) if ents else 0.0,
    )


@torch.no_grad()
def evaluate_d4(model, args, split, n, max_steps, cells_t):
    env = SokobanEnv(8 * n, max_steps=max_steps)
    env.end_on_deadlock(args.end_on_deadlock)
    folder = Path(ROOT) / "data" / "boxoban-levels" / ("unfiltered" if split == "boxoban" else split)
    levels = env.load_levels((folder if split == "hard" else folder / "valid") / "000.txt")
    if n > len(levels):
        raise ValueError(f"{split}: insufficient levels ({len(levels)})")
    lvls = np.array(list(levels[:n]), dtype=np.int32)
    winners, stats = collect_d4_winners(
        model, env, lvls, max_steps, args.device, args.bf16, cells_t,
        ticks=args.ticks, init_ticks=args.init_ticks, temp=0.0,
    )
    # Also compute 1x greedy win moves specifically
    w_1x = [w for w in winners if 0 in w["win_syms"]]
    # Re-read exact sym=0 solve length from env.steps
    solved = env.solved.astype(bool).reshape(n, 8)
    lengths = env.steps.reshape(n, 8)
    s0_wins = solved[:, 0]
    s0_moves = float(lengths[s0_wins, 0].mean()) if s0_wins.any() else None
    return dict(
        solve_1x=stats["solve_1x"],
        solve_d4=stats["solve_d4"],
        solve_avg=stats["solve_avg"],
        d4_gap=stats["d4_gap"],
        move1_div=stats["move1_div"],
        move1_uniq=stats["move1_uniq"],
        moves_1x=s0_moves,
        moves_d4=stats["mean_win_moves"],
    )


@torch.no_grad()
def evaluate_distant(model, device, bf16, ticks, init_ticks):
    board, desired = paired_rooms()
    model.eval()
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16, cache_enabled=False):
        logits = model(board.to(device), ticks=ticks, init_ticks=init_ticks)[0].cpu()
    model.train()
    correct = (logits.argmax(1) == desired).view(-1, 2)
    p = logits.softmax(1)
    tv = .5 * (p[::2] - p[1::2]).abs().sum(1)
    return float(correct.all(1).float().mean()), float(tv.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--init", required=True, help="starting DRC checkpoint (e.g. weights/drc/medium/model.pt)")
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset", choices=("boxoban", "medium"), default="medium")
    p.add_argument("--train-files", type=int)
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--boards", type=int, default=256, help="fresh training boards per round (x8 D4 = parallel envs)")
    p.add_argument("--max-steps", type=int, default=160)
    p.add_argument("--hard-max-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-len", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--entropy", type=float, default=0.005)
    p.add_argument("--mode", choices=("fail-only", "shortest-all"), default="fail-only",
                   help="fail-only (A3: correct failed orientations, preserve winners) or shortest-all (A2)")
    p.add_argument("--keep-all8", type=float, default=0.25)
    p.add_argument("--max-per-board", type=int, default=2)
    p.add_argument("--ticks", type=int, default=4)
    p.add_argument("--init-ticks", type=int, default=8)
    p.add_argument("--tick-schedule", help="optional init:ticks schedule during training, e.g. 4:2,8:4,16:8")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-n", type=int, default=128)
    p.add_argument("--hard-eval-n", type=int, default=256)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--end-on-deadlock", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    args.bf16 = args.device == "cuda" and args.bf16 is not False
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    elif args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    directory = Path(ROOT) / "runs" / args.run
    if (directory / "metrics.jsonl").exists():
        raise SystemExit(f"run {args.run} already exists; pick a new run name")
    directory.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.init, map_location="cpu", weights_only=True)
    arch = architecture(ck["args"])
    model = DRC(**arch, ticks=args.ticks, init_ticks=args.init_ticks).to(
        args.device, memory_format=torch.channels_last if args.device == "cuda" else torch.contiguous_format
    )
    model.load_state_dict(ck["model"])
    params = sum(x.numel() for x in model.parameters())

    env, levels = environment(args, args.dataset, 8 * args.boards, train=True)
    cells_t = torch.as_tensor(CELLS, device=args.device, dtype=torch.long) if args.device == "cuda" else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=(args.device == "cuda"))
    schedule = parse_schedule(args.tick_schedule)

    saved_args = dict(vars(args), **arch, augment=True, teacher=None, distill_coef=0., distill_decay=True)
    metrics = directory / "metrics.jsonl"
    header = dict(config="d4_si", args=saved_args, params=params, init=args.init)
    append(metrics, header)
    print(json.dumps(header), flush=True)

    best_1x, best_d4 = -1.0, -1.0
    origin = time.monotonic()

    def run_eval(rd):
        nonlocal best_1x, best_d4
        val = evaluate_d4(model, args, args.dataset, args.eval_n, args.max_steps, cells_t)
        hard = evaluate_d4(model, args, "hard", args.hard_eval_n, args.hard_max_steps, cells_t)
        dist, tv = evaluate_distant(model, args.device, args.bf16, args.ticks, args.init_ticks)
        scores = dict(
            valid_1x=val["solve_1x"], valid_d4=val["solve_d4"], valid_avg=val["solve_avg"],
            valid_moves_1x=val["moves_1x"], valid_moves_d4=val["moves_d4"],
            hard_1x=hard["solve_1x"], hard_d4=hard["solve_d4"], hard_avg=hard["solve_avg"],
            hard_d4_gap=hard["d4_gap"], hard_move1_div=hard["move1_div"], hard_move1_uniq=hard["move1_uniq"],
            hard_moves_1x=hard["moves_1x"], hard_moves_d4=hard["moves_d4"],
            distant=dist, distant_tv=tv,
        )
        elapsed = time.monotonic() - origin
        row = dict(round=rd, eval=scores, min=elapsed / 60, time=time.time())
        append(metrics, row)
        print(json.dumps(row), flush=True)

        # Save in standard DRC checkpoint format so eval_drc.py / train_drc.py --init/--teacher load it directly!
        ckpt = dict(model=model.state_dict(), optimizer=opt.state_dict(), args=saved_args,
                    iter=rd, stage=0, best=max(best_1x, scores["hard_1x"]),
                    best_hard=max(best_d4, scores["hard_d4"]), elapsed=elapsed)

        def save(name):
            torch.save(ckpt, directory / "checkpoint.tmp")
            (directory / "checkpoint.tmp").replace(directory / name)

        if scores["hard_1x"] > best_1x:
            best_1x = scores["hard_1x"]
            save("best.pt")
        if scores["hard_d4"] > best_d4:
            best_d4 = scores["hard_d4"]
            save("best-hard.pt")
        save("model.pt")

    run_eval(0)
    for rd in range(1, args.rounds + 1):
        t0 = time.monotonic()
        frac = (rd - 1) / max(args.rounds - 1, 1)
        lr = args.min_lr + .5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        batch_lvls = rng.integers(levels.start, levels.stop, size=args.boards)
        winners, cstats = collect_d4_winners(
            model, env, batch_lvls, args.max_steps, args.device, args.bf16, cells_t,
            ticks=args.ticks, init_ticks=args.init_ticks,
        )
        t1 = time.monotonic()
        examples = build_training_examples(winners, rng, mode=args.mode, keep_all8=args.keep_all8, max_per_board=args.max_per_board)
        tstats = {}
        for _ in range(args.epochs):
            tstats = train_on_examples(
                model, opt, examples, batch_size=args.batch_size, chunk_len=args.chunk_len,
                label_smoothing=args.label_smoothing, entropy_coef=args.entropy,
                device=args.device, bf16=args.bf16, rng=rng, schedule=schedule,
            )
        t2 = time.monotonic()
        row = dict(
            round=rd, lr=lr, **cstats, **tstats,
            collect_s=round(t1 - t0, 2), train_s=round(t2 - t1, 2),
            min=(t2 - origin) / 60, time=time.time(),
        )
        append(metrics, row)
        print(json.dumps(row), flush=True)
        if rd % args.eval_every == 0 or rd == args.rounds:
            run_eval(rd)


if __name__ == "__main__":
    main()
