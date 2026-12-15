"""Phase 2: Exact-solver failure anatomy on D4-DRC (matching INTERP.md + deeper loop & length diagnostics).

Runs on hard/002.txt (n=1000) at specified (init_ticks, ticks).
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from d4drc.model import load_d4drc, pool
from soko.env import SokobanEnv, solve_rows

GLYPH = {0: " ", 1: "#", 2: ".", 4: "$", 6: "*", 8: "@", 10: "+"}
OFFSETS = [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 80]


def rows(board):
    return ["".join(GLYPH[int(x)] for x in r) for r in board]


def solvable(board, cache, max_states):
    key = board.tobytes()
    if key not in cache:
        res = solve_rows(rows(board), max_states)
        status = res["status"]
        cache[key] = (True if status == "solved" else False if status == "unsolvable" else None,
                      res.get("moves"))
    return cache[key][0]


@torch.inference_mode()
def rollout(model, env, n, device):
    env.reset(np.arange(n), np.arange(n))
    state, alive = None, np.ones(n, bool)
    obs, acts, probs, vals, feats, inv_feats, entering = [], [], [], [], [], [], []
    final = np.zeros((n, env.h, env.w), np.uint8)
    while alive.any():
        o = env.obs.copy()
        logits, value, state = model(torch.tensor(o, device=device), state)
        p = logits.softmax(1)
        a = logits.argmax(1).cpu().numpy()
        # Full pooled [n, 6 * 2 * width]
        f = torch.cat([pool(x.float()) for x in state], 1).half().cpu().numpy()
        # D4-invariant pooled: mean over the 8 orientations -> [n, 6 * 2 * groups]
        inv = []
        for x in state:
            # x: [n, G*8, H, W] -> [n, G, 8, H, W] -> spatial amax/mean, then ori mean
            xg = x.float().reshape(n, model.groups, 8, env.h, env.w)
            inv.append(xg.amax((3, 4)).mean(2))
            inv.append(xg.mean((3, 4)).mean(2))
        finv = torch.cat(inv, 1).half().cpu().numpy()
        obs.append(o); acts.append(a); probs.append(p.cpu().numpy()); vals.append(value.cpu().numpy())
        feats.append(f); inv_feats.append(finv); entering.append(alive.copy())
        env.step(a)
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended
    stack = lambda xs: np.stack(xs, 1)
    return dict(obs=stack(obs), act=stack(acts), p=stack(probs), v=stack(vals),
                f=stack(feats), finv=stack(inv_feats), alive=stack(entering), final=final)


def find_pnr(boards, final, cache, max_states):
    states = list(boards) + [final]
    if solvable(final, cache, max_states) is not False:
        return None, solvable(final, cache, max_states) is None
    lo, hi, unknown = 0, len(states) - 1, False
    while hi - lo > 1:
        mid = (lo + hi) // 2
        s = solvable(states[mid], cache, max_states)
        unknown |= s is None
        if s is False:
            hi = mid
        else:
            lo = mid
    return hi, unknown


def revisits(boards):
    seen, out = set(), []
    for b in boards:
        k = b.tobytes()
        out.append(k in seen)
        seen.add(k)
    return np.array(out)


def cycle_length(boards):
    """Detect the period of the final repeating cycle (if the last state appeared earlier)."""
    if len(boards) < 2:
        return None
    last = boards[-1].tobytes()
    for back in range(1, len(boards)):
        if boards[-1 - back].tobytes() == last:
            return back
    return None


def aligned(series_by_ep, anchors, offsets):
    out = {}
    for k in offsets:
        xs = [s[a + k] for s, a in zip(series_by_ep, anchors) if 0 <= a + k < len(s)]
        out[k] = (float(np.mean(xs)), len(xs)) if xs else (None, 0)
    return out


def rank_auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    x = np.concatenate([pos, neg])
    r = x.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def probe(feats, labels, groups, seed=0, epochs=300):
    rng = np.random.default_rng(seed)
    eps = np.unique(groups)
    test_eps = set(rng.choice(eps, len(eps) // 4, replace=False).tolist())
    test = np.array([g in test_eps for g in groups])
    x = torch.tensor(feats, dtype=torch.float32)
    mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-4
    x = (x - mu) / sd
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    pos = y[~test].mean().clamp(1e-3, 1 - 1e-3)
    weight = torch.where(y[~test] > 0, 0.5 / pos, 0.5 / (1 - pos))
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[~test] @ w + b, y[~test], weight=weight)
        (loss + 1e-3 * w.square().sum()).backward()
        opt.step()
    with torch.no_grad():
        score = (x @ w + b).sigmoid().numpy()
    yt, st = labels[test], score[test]
    auc = rank_auc(st[yt > 0], st[yt <= 0])
    return score, test, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--levels", default=str(ROOT / "data/boxoban-levels/hard/002.txt"))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--init-ticks", type=int, default=8)
    ap.add_argument("--ticks", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-states", type=int, default=2_000_000)
    ap.add_argument("--solve-init-n", type=int, default=256,
                    help="Also compute initial optimal move count for first K boards")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    model, saved, it = load_d4drc(args.checkpoint, args.device)
    model.init_ticks = args.init_ticks
    model.ticks = args.ticks
    env = SokobanEnv(args.n, max_steps=args.max_steps)
    env.end_on_deadlock(True)
    levels = env.load_levels(args.levels)
    assert len(levels) >= args.n
    print(f"{args.checkpoint} iter={it} ticks={model.init_ticks}:{model.ticks} n={args.n}", flush=True)

    R = rollout(model, env, args.n, args.device)
    won = env.solved.astype(bool).copy()
    dead = env.deadlocked.astype(bool).copy() & ~won
    T = R["alive"].sum(1)
    print(f"Rollout done in {time.time()-t0:.1f}s: won={won.sum()}/{args.n} dead={dead.sum()} to={(~won & ~dead).sum()}", flush=True)

    cache, eps = {}, []
    for i in range(args.n):
        t = int(T[i])
        boards = R["obs"][i, :t]
        pushes = np.cumsum([(boards[k + 1] & 4 != boards[k] & 4).any() if k + 1 < t else
                            (R["final"][i] & 4 != boards[k] & 4).any() for k in range(t)])
        rev = revisits(list(boards) + [R["final"][i]])
        boxes_on_goal_init = int(((boards[0] & 6) == 6).sum())
        boxes_on_goal_final = int(((R["final"][i] & 6) == 6).sum())
        ep = dict(
            i=i, T=t, won=bool(won[i]), dead=bool(dead[i]),
            pushes=int(pushes[-1]) if t else 0,
            revisit_frac=float(rev.mean()),
            boxes_on_goal_init=boxes_on_goal_init,
            boxes_on_goal_final=boxes_on_goal_final,
            v0=float(R["v"][i, 0]),
            p0=float(R["p"][i, 0].max()),
        )
        if i < args.solve_init_n:
            res0 = solve_rows(rows(boards[0]), args.max_states)
            ep["init_opt_moves"] = res0.get("moves") if res0["status"] == "solved" else None
        if not won[i]:
            pnr, unknown = find_pnr(boards, R["final"][i], cache, args.max_states)
            ep.update(pnr=pnr, unknown=unknown)
            if pnr is not None:
                fatal = pnr - 1
                ep.update(
                    fatal=fatal, fatal_frac=fatal / t, fatal_push=int(pushes[fatal]),
                    fatal_p=float(R["p"][i, fatal].max()), steps_after=t - pnr,
                    revisit_after=float(rev[pnr:].mean()),
                )
            else:
                fin = solve_rows(rows(R["final"][i]), args.max_states)
                cyc = cycle_length(list(boards) + [R["final"][i]])
                ep.update(
                    remaining_moves=fin.get("moves"),
                    first_revisit=int(np.argmax(rev)) if rev.any() else None,
                    cycle_period=cyc,
                    mean_p=float(R["p"][i, :t].max(-1).mean()),
                    mean_v=float(R["v"][i, :t].mean()),
                )
        eps.append(ep)
    print(f"Solver done ({len(cache)} calls, {time.time()-t0:.1f}s)", flush=True)

    fails = [e for e in eps if not e["won"]]
    irrev = [e for e in fails if e.get("pnr") is not None]
    loops = [e for e in fails if e.get("pnr") is None]
    won_eps = [e for e in eps if e["won"]]

    q = lambda x: dict(mean=float(x.mean()), p10=float(np.percentile(x, 10)),
                       median=float(np.median(x)), p90=float(np.percentile(x, 90)),
                       frac_ge_0_9=float((x >= 0.9).mean())) if len(x) else None

    summary = dict(
        checkpoint=str(args.checkpoint), iter=it, ticks=[model.init_ticks, model.ticks], n=args.n,
        won=int(won.sum()), deadlock_ended=int(dead.sum()), timeout=int((~won & ~dead).sum()),
        irreversible=len(irrev), solvable_at_end=len(loops),
        unknown=sum(e.get("unknown", False) for e in fails),
        irreversible_by_end=dict(Counter("deadlock" if e["dead"] else "timeout" for e in irrev)),
        solvable_at_end_by_end=dict(Counter("deadlock" if e["dead"] else "timeout" for e in loops)),
    )

    def won_conf(push_only):
        xs = []
        for e in won_eps:
            i, t = e["i"], e["T"]
            b = R["obs"][i, :t]
            for k in range(t):
                nxt = b[k + 1] if k + 1 < t else R["final"][i]
                if not push_only or ((nxt & 4) != (b[k] & 4)).any():
                    xs.append(R["p"][i, k].max())
        return np.array(xs)

    wc_all, wc_push = won_conf(False), won_conf(True)
    fp = np.array([e["fatal_p"] for e in irrev])
    summary["confidence"] = dict(fatal_move=q(fp), won_all_moves=q(wc_all), won_pushes=q(wc_push))
    summary["fatal_timing"] = dict(
        step=q(np.array([e["fatal"] for e in irrev], float)),
        frac_of_episode=q(np.array([e["fatal_frac"] for e in irrev])),
        push_index=dict(sorted(Counter(min(e["fatal_push"], 10) for e in irrev).items())),
        steps_survived_after=q(np.array([e["steps_after"] for e in irrev], float)),
        revisit_after=q(np.array([e["revisit_after"] for e in irrev])),
    )
    summary["solvable_loops"] = dict(
        count=len(loops),
        pushes_made=q(np.array([e["pushes"] for e in loops], float)),
        zero_push_loops=int(sum(e["pushes"] == 0 for e in loops)),
        boxes_on_goal_final=dict(sorted(Counter(e["boxes_on_goal_final"] for e in loops).items())),
        remaining_optimal_moves=q(np.array([e["remaining_moves"] for e in loops if e.get("remaining_moves")], float)),
        revisit_frac=q(np.array([e["revisit_frac"] for e in loops])),
        first_revisit_step=q(np.array([e["first_revisit"] for e in loops if e.get("first_revisit") is not None], float)),
        cycle_period_hist=dict(sorted(Counter(
            "none" if e.get("cycle_period") is None else str(min(e["cycle_period"], 12))
            for e in loops
        ).items())),
        mean_top_p=q(np.array([e["mean_p"] for e in loops])),
        mean_v=q(np.array([e["mean_v"] for e in loops])),
    )

    # t=0 predictability
    v0_won = np.array([e["v0"] for e in won_eps])
    v0_fail = np.array([e["v0"] for e in fails])
    v0_irrev = np.array([e["v0"] for e in irrev])
    v0_loop = np.array([e["v0"] for e in loops])
    summary["t0_signal"] = dict(
        v0_auc_win_vs_fail=rank_auc(v0_won, v0_fail),
        v0_auc_win_vs_loop=rank_auc(v0_won, v0_loop),
        v0_auc_win_vs_irrev=rank_auc(v0_won, v0_irrev),
        v0_mean_won=float(v0_won.mean()), v0_mean_fail=float(v0_fail.mean()),
        v0_mean_loop=float(v0_loop.mean()) if len(v0_loop) else None,
        v0_mean_irrev=float(v0_irrev.mean()) if len(v0_irrev) else None,
        p0_mean_won=float(np.mean([e["p0"] for e in won_eps])),
        p0_mean_fail=float(np.mean([e["p0"] for e in fails])),
    )

    # Optimal length stratification (first solve_init_n boards)
    init_solved = [e for e in eps[:args.solve_init_n] if e.get("init_opt_moves") is not None]
    if init_solved:
        bins = [(0, 45), (46, 60), (61, 80), (81, 120), (121, 999)]
        strat = {}
        for lo, hi in bins:
            sub = [e for e in init_solved if lo <= e["init_opt_moves"] <= hi]
            if not sub:
                continue
            strat[f"{lo}-{hi}"] = dict(
                n=len(sub),
                win=float(np.mean([e["won"] for e in sub])),
                irrev=float(np.mean([(not e["won"]) and (e.get("pnr") is not None) for e in sub])),
                loop=float(np.mean([(not e["won"]) and (e.get("pnr") is None) for e in sub])),
            )
        summary["by_optimal_length"] = strat

    # Linear probes on pooled state (full and D4-invariant) for "already unsolvable"
    for key_feat, name_feat in [("f", "full"), ("finv", "d4_invariant")]:
        feats, labels, groups = [], [], []
        for e in eps:
            if e["won"] or e.get("pnr") is not None:
                t = e["T"]
                lab = np.zeros(t) if e["won"] else (np.arange(t) >= e["pnr"]).astype(float)
                feats.append(R[key_feat][e["i"], :t])
                labels.append(lab)
                groups.append(np.full(t, e["i"]))
        feats, labels, groups = np.concatenate(feats), np.concatenate(labels), np.concatenate(groups)
        score, test, auc = probe(feats, labels, groups)
        probe_by_ep, pos = {}, 0
        for e in eps:
            if e["won"] or e.get("pnr") is not None:
                probe_by_ep[e["i"]] = score[pos:pos + e["T"]]
                pos += e["T"]
        test_irrev = [e for e in irrev if test[np.flatnonzero(groups == e["i"])[0]]]
        pre = np.concatenate([probe_by_ep[e["i"]][:e["pnr"]] for e in test_irrev] or [np.zeros(0)])
        post = np.concatenate([probe_by_ep[e["i"]][e["pnr"]:] for e in test_irrev] or [np.zeros(0)])
        summary[f"probe_{name_feat}_auc_heldout"] = auc
        summary[f"probe_{name_feat}_auc_within_failures"] = rank_auc(post, pre)
        if key_feat == "f":
            full_probe_by_ep, full_test_irrev = probe_by_ep, test_irrev

    vpre = np.concatenate([R["v"][e["i"], :e["pnr"]] for e in irrev])
    vpost = np.concatenate([R["v"][e["i"], e["pnr"]:e["T"]] for e in irrev])
    summary["value_auc_within_failures"] = rank_auc(-vpost, -vpre)

    dv_fatal = np.array([R["v"][e["i"], e["pnr"]] - R["v"][e["i"], e["pnr"] - 1]
                         for e in irrev if e["pnr"] < e["T"]])
    dv_push = []
    for e in won_eps:
        i, t = e["i"], e["T"]
        b = R["obs"][i, :t]
        for k in range(t - 1):
            if ((b[k + 1] & 4) != (b[k] & 4)).any():
                dv_push.append(R["v"][i, k + 1] - R["v"][i, k])
    summary["value_delta"] = dict(fatal=q(dv_fatal), won_pushes=q(np.array(dv_push)))

    # PNR-aligned series
    ent = -(R["p"] * np.log(R["p"] + 1e-9)).sum(-1)
    pick = lambda arr, es: [arr[e["i"], :e["T"]] for e in es]
    anchors = [e["pnr"] for e in irrev]
    sig = {}
    for name, arr in [("value", R["v"]), ("entropy", ent), ("top_p", R["p"].max(-1))]:
        a = aligned(pick(arr, irrev), anchors, OFFSETS)
        sig[name] = {str(k): v[0] for k, v in a.items()}
    sig["n_at_offset"] = {str(k): v[1] for k, v in aligned(pick(R["v"], irrev), anchors, OFFSETS).items()}
    sig["probe_p_unsolvable"] = {str(k): v[0] for k, v in aligned(
        [full_probe_by_ep[e["i"]] for e in full_test_irrev],
        [e["pnr"] for e in full_test_irrev], OFFSETS).items()}
    rv = [revisits(list(R["obs"][e["i"], :e["T"]])).astype(float) for e in irrev]
    sig["revisit"] = {str(k): v[0] for k, v in aligned(rv, anchors, OFFSETS).items()}
    summary["aligned"] = sig

    print(json.dumps(summary, indent=1, default=str))
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(dict(summary=summary, episodes=eps), indent=1, default=str))
    print(f"Saved {args.json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
