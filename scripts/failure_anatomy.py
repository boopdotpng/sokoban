"""Where and how greedy DRC episodes fail, measured with the exact solver.

For every failed episode, binary-search the trajectory for the point of no return (PNR):
the first state the optimal solver proves unsolvable. Then ask:
  1. How many failures are irreversible mistakes vs. loops in a still-solvable state?
  2. Was the fatal move confident? (compared with ordinary moves and pushes in won games)
  3. Does the model notice? Value head, entropy and revisits aligned to the PNR, plus a
     linear probe on pooled recurrent state trained to predict "already unsolvable".

    python scripts/failure_anatomy.py weights/drc/medium/model.pt \
        --levels data/boxoban-levels/hard/003.txt --n 500 --json runs/interp/anatomy.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soko.env import SokobanEnv, solve_rows
from zero.drc import load_drc, pool

GLYPH = {0: " ", 1: "#", 2: ".", 4: "$", 6: "*", 8: "@", 10: "+"}
OFFSETS = [-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 80]


def rows(board):
    return ["".join(GLYPH[int(x)] for x in r) for r in board]


def solvable(board, cache, max_states):
    key = board.tobytes()
    if key not in cache:
        status = solve_rows(rows(board), max_states)["status"]
        cache[key] = True if status == "solved" else False if status == "unsolvable" else None
    return cache[key]


@torch.inference_mode()
def rollout(model, env, n, device):
    """Greedy play. Returns per-step lists, plus final boards."""
    env.reset(np.arange(n), np.arange(n))
    state, alive = None, np.ones(n, bool)
    obs, acts, probs, vals, feats, entering = [], [], [], [], [], []
    final = np.zeros((n, env.h, env.w), np.uint8)
    while alive.any():
        o = env.obs.copy()
        logits, value, state = model(torch.tensor(o, device=device), state)
        p = logits.softmax(1)
        a = logits.argmax(1).cpu().numpy()
        f = torch.cat([pool(x.float()) for x in state], 1).half().cpu().numpy()
        obs.append(o); acts.append(a); probs.append(p.cpu().numpy()); vals.append(value.cpu().numpy())
        feats.append(f); entering.append(alive.copy())
        env.step(a)
        ended = alive & env.done.astype(bool)
        final[ended] = env.obs[ended]
        alive &= ~ended
    stack = lambda xs: np.stack(xs, 1)  # [n, T, ...]
    return dict(obs=stack(obs), act=stack(acts), p=stack(probs), v=stack(vals), f=stack(feats),
                alive=stack(entering), final=final)


def find_pnr(boards, final, cache, max_states):
    """boards[t] is the state before move t; states are boards[0..T-1] + final.
    Returns (index of first unsolvable state, unknown flag). Solvability is monotone."""
    states = list(boards) + [final]
    if solvable(final, cache, max_states) is not False:
        return None, solvable(final, cache, max_states) is None
    lo, hi, unknown = 0, len(states) - 1, False  # states[lo] solvable (assumed), states[hi] not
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


def aligned(series_by_ep, anchors, offsets):
    out = {}
    for k in offsets:
        xs = [s[a + k] for s, a in zip(series_by_ep, anchors) if 0 <= a + k < len(s)]
        out[k] = (float(np.mean(xs)), len(xs)) if xs else (None, 0)
    return out


def probe(feats, labels, groups, seed=0, epochs=300):
    """Logistic regression on pooled state, split by episode. Returns predict fn and held-out AUC."""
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
    order = np.argsort(st)
    ranks = np.empty(len(st)); ranks[order] = np.arange(len(st))
    npos = yt.sum()
    auc = (ranks[yt > 0].sum() - npos * (npos - 1) / 2) / (npos * (len(yt) - npos)) if 0 < npos < len(yt) else None
    return score, test, float(auc) if auc is not None else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--levels", default="data/boxoban-levels/hard/003.txt")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--init-ticks", type=int)
    ap.add_argument("--ticks", type=int)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--max-states", type=int, default=2_000_000)
    ap.add_argument("--no-end-on-deadlock", action="store_true",
                    help="keep playing after a simple deadlock (off-distribution for training)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    model, saved, it = load_drc(args.checkpoint, args.device)
    if args.init_ticks: model.init_ticks = args.init_ticks
    if args.ticks: model.ticks = args.ticks
    env = SokobanEnv(args.n, max_steps=args.max_steps)
    env.end_on_deadlock(not args.no_end_on_deadlock)
    levels = env.load_levels(args.levels)
    assert len(levels) >= args.n
    print(f"{args.checkpoint} iter={it} ticks={model.init_ticks}:{model.ticks} n={args.n} {args.levels}", flush=True)
    R = rollout(model, env, args.n, args.device)
    won = env.solved.astype(bool).copy()
    dead = env.deadlocked.astype(bool).copy() & ~won
    T = R["alive"].sum(1)

    cache, eps = {}, []
    for i in range(args.n):
        t = int(T[i])
        boards = R["obs"][i, :t]
        pushes = np.cumsum([(boards[k + 1] & 4 != boards[k] & 4).any() if k + 1 < t else
                            (R["final"][i] & 4 != boards[k] & 4).any() for k in range(t)])
        rev = revisits(list(boards) + [R["final"][i]])
        ep = dict(i=i, T=t, won=bool(won[i]), dead=bool(dead[i]), pushes=int(pushes[-1]) if t else 0,
                  revisit_frac=float(rev.mean()))
        if not won[i]:
            pnr, unknown = find_pnr(boards, R["final"][i], cache, args.max_states)
            ep.update(pnr=pnr, unknown=unknown)
            if pnr is not None:
                fatal = pnr - 1  # the move that produced the first unsolvable state
                ep.update(fatal=fatal, fatal_frac=fatal / t, fatal_push=int(pushes[fatal]),
                          fatal_p=float(R["p"][i, fatal].max()), steps_after=t - pnr,
                          revisit_after=float(rev[pnr:].mean()))
            else:
                fin = solve_rows(rows(R["final"][i]), args.max_states)
                ep.update(remaining_moves=fin.get("moves"), first_revisit=int(np.argmax(rev)) if rev.any() else None)
        eps.append(ep)
    print(f"solver calls: {len(cache)}", flush=True)

    fails = [e for e in eps if not e["won"]]
    irrev = [e for e in fails if e.get("pnr") is not None]
    loops = [e for e in fails if e.get("pnr") is None]
    summary = dict(checkpoint=str(args.checkpoint), iter=it, ticks=[model.init_ticks, model.ticks], n=args.n,
                   won=int(won.sum()), deadlock_ended=int(dead.sum()), timeout=int((~won & ~dead).sum()),
                   irreversible=len(irrev), solvable_at_end=len(loops),
                   unknown=sum(e.get("unknown", False) for e in fails))
    summary["irreversible_by_end"] = Counter("deadlock" if e["dead"] else "timeout" for e in irrev)
    summary["solvable_at_end_by_end"] = Counter("deadlock" if e["dead"] else "timeout" for e in loops)

    # Confidence of the fatal move vs ordinary moves / pushes in won games.
    def won_conf(push_only):
        xs = []
        for e in eps:
            if not e["won"]: continue
            i, t = e["i"], e["T"]
            b = R["obs"][i, :t]
            for k in range(t):
                nxt = b[k + 1] if k + 1 < t else R["final"][i]
                if not push_only or ((nxt & 4) != (b[k] & 4)).any():
                    xs.append(R["p"][i, k].max())
        return np.array(xs)
    wc_all, wc_push = won_conf(False), won_conf(True)
    fp = np.array([e["fatal_p"] for e in irrev])
    q = lambda x: dict(mean=float(x.mean()), p10=float(np.percentile(x, 10)), median=float(np.median(x)),
                       frac_ge_0_9=float((x >= 0.9).mean())) if len(x) else None
    summary["confidence"] = dict(fatal_move=q(fp), won_all_moves=q(wc_all), won_pushes=q(wc_push))
    summary["fatal_timing"] = dict(
        step=q(np.array([e["fatal"] for e in irrev], float)),
        frac_of_episode=q(np.array([e["fatal_frac"] for e in irrev])),
        push_index=Counter(min(e["fatal_push"], 10) for e in irrev),
        steps_survived_after=q(np.array([e["steps_after"] for e in irrev], float)),
        revisit_after=q(np.array([e["revisit_after"] for e in irrev])))
    summary["solvable_loops"] = dict(
        remaining_optimal_moves=q(np.array([e["remaining_moves"] for e in loops if e.get("remaining_moves")], float)),
        revisit_frac=q(np.array([e["revisit_frac"] for e in loops])),
        first_revisit_step=q(np.array([e["first_revisit"] for e in loops if e.get("first_revisit") is not None], float)))

    # Signals aligned to the PNR (state index; offset 0 = first unsolvable state).
    ent = -(R["p"] * np.log(R["p"] + 1e-9)).sum(-1)
    pick = lambda arr, es: [arr[e["i"], :e["T"]] for e in es]
    anchors = [e["pnr"] for e in irrev]
    # Matched control: won episodes at the same absolute steps.
    won_eps = [e for e in eps if e["won"]]
    def won_at(arr, steps):
        out = {}
        for k, s in steps.items():
            xs = [arr[e["i"], s] for e in won_eps if s < e["T"]]
            out[k] = float(np.mean(xs)) if xs else None
        return out

    # Linear probe on pooled recurrent state: is the current state already unsolvable?
    feats, labels, groups, owner = [], [], [], []
    for e in eps:
        if e["won"] or e.get("pnr") is not None:
            t = e["T"]
            lab = np.zeros(t) if e["won"] else (np.arange(t) >= e["pnr"]).astype(float)
            feats.append(R["f"][e["i"], :t]); labels.append(lab); groups.append(np.full(t, e["i"]))
    feats, labels, groups = np.concatenate(feats), np.concatenate(labels), np.concatenate(groups)
    score, test, auc = probe(feats, labels, groups)
    probe_by_ep, pos = {}, 0
    for e in eps:
        if e["won"] or e.get("pnr") is not None:
            probe_by_ep[e["i"]] = score[pos:pos + e["T"]]; pos += e["T"]
    test_irrev = [e for e in irrev if test[np.flatnonzero(groups == e["i"])[0]]]
    summary["probe_auc_heldout"] = auc
    # Harder test: within failing episodes only (same level), before vs after the PNR.
    def rank_auc(pos, neg):
        if not len(pos) or not len(neg): return None
        x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
        return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
    pre = np.concatenate([probe_by_ep[e["i"]][:e["pnr"]] for e in test_irrev] or [np.zeros(0)])
    post = np.concatenate([probe_by_ep[e["i"]][e["pnr"]:] for e in test_irrev] or [np.zeros(0)])
    summary["probe_auc_within_failures"] = rank_auc(post, pre)
    vpre = np.concatenate([R["v"][e["i"], :e["pnr"]] for e in irrev])
    vpost = np.concatenate([R["v"][e["i"], e["pnr"]:e["T"]] for e in irrev])
    summary["value_auc_within_failures"] = rank_auc(-vpost, -vpre)
    # Value change across the fatal move vs across pushes in won games.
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

    sig = {}
    for name, arr in [("value", R["v"]), ("entropy", ent), ("top_p", R["p"].max(-1))]:
        a = aligned(pick(arr, irrev), anchors, OFFSETS)
        sig[name] = {k: v[0] for k, v in a.items()}
    sig["n_at_offset"] = {k: v[1] for k, v in aligned(pick(R["v"], irrev), anchors, OFFSETS).items()}
    sig["probe_p_unsolvable(heldout eps)"] = {k: v[0] for k, v in aligned(
        [probe_by_ep[e["i"]] for e in test_irrev], [e["pnr"] for e in test_irrev], OFFSETS).items()}
    rv = [revisits(list(R["obs"][e["i"], :e["T"]])).astype(float) for e in irrev]
    sig["revisit"] = {k: v[0] for k, v in aligned(rv, anchors, OFFSETS).items()}
    # Won-episode control at the median PNR step.
    med = int(np.median(anchors)) if anchors else 0
    sig["won_control_at_median_pnr_step"] = dict(
        step=med, value=won_at(R["v"], {0: med})[0], entropy=won_at(ent, {0: med})[0],
        probe=float(np.mean([probe_by_ep[e["i"]][med] for e in won_eps if med < e["T"]])))
    # Realization latency: first state at/after PNR where probe or value crosses the won-control 10th pct.
    v_won = np.concatenate([R["v"][e["i"], :e["T"]] for e in won_eps])
    v_lo = float(np.percentile(v_won, 10))
    def latency(series, anchors_, thresh, below):
        out = []
        for s, a in zip(series, anchors_):
            hit = np.flatnonzero((s[a:] < thresh) if below else (s[a:] > thresh))
            out.append(int(hit[0]) if len(hit) else None)
        return out
    lat_v = latency(pick(R["v"], irrev), anchors, v_lo, True)
    lat_p = latency([probe_by_ep[e["i"]] for e in test_irrev], [e["pnr"] for e in test_irrev], 0.5, False)
    fmt = lambda xs: dict(noticed=sum(x is not None for x in xs), of=len(xs),
                          median_steps=float(np.median([x for x in xs if x is not None])) if any(x is not None for x in xs) else None)
    sig["latency_value_below_won_p10"] = dict(threshold=v_lo, **fmt(lat_v))
    sig["latency_probe_above_0.5"] = fmt(lat_p)
    summary["aligned"] = sig

    print(json.dumps(summary, indent=1, default=str))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(summary=summary, episodes=eps), indent=1, default=str))


if __name__ == "__main__":
    main()
