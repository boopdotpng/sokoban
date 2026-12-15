"""Diagnostic interpretability for DRC timeout/tick behavior.

Answers five questions on a checkpoint (zero training changes):
  1. Oscillation: repeated opposite-direction walking in timed-out tails.
  2. Limit cycles: exact board-state revisits, unique tail states, moves since last push.
  3. Indecision: policy entropy, top-1 confidence, argmax flip rate across ticks k=1..32.
  4. Hidden-state stability: ||h||, ||c||, ||h_k - h_{k-1}||, ||h_k - h_{k-2}|| across ticks & steps.
  5. Move budget: whether 2x / 4x episode horizon recovers timed-out boards.
"""
import argparse
from collections import Counter
import numpy as np
import torch

from soko.env import ROOT, SokobanEnv
from zero.drc import load_drc, pool
from zero.train_drc import environment


def parse_pairs(spec):
    out = []
    for item in spec.split(","):
        a, b = item.split(":")
        out.append((int(a), int(b)))
    return out


@torch.no_grad()
def tick_dynamics(model, boards, max_ticks, device):
    """Run 1..max_ticks from zero state on a batch of boards and inspect convergence."""
    obs = torch.as_tensor(boards, device=device)
    planes = (obs[..., None] & model.bits).ne(0).permute(0, 3, 1, 2)
    board = model.encoder(planes.float())
    state = (torch.zeros_like(board),) * (2 * model.layers)
    prev_h, prev2_h, prev_p, prev_act = None, None, None, None
    rows = []
    for k in range(1, max_ticks + 1):
        state = model.think(board, state, 1)
        h, c = state[-2].float(), state[-1].float()
        player = (state[-2] * planes[:, 3:4]).sum((2, 3))
        z = model.head(torch.cat((player, pool(state[-2])), 1))
        logits = model.policy(z).float()
        p = logits.softmax(-1)
        ent = -(p * logits.log_softmax(-1)).sum(-1).mean().item()
        conf = p.amax(-1).mean().item()
        act = logits.argmax(-1)
        h_norm = h.flatten(1).norm(dim=1).mean().item()
        c_norm = c.flatten(1).norm(dim=1).mean().item()
        dh1 = (h - prev_h).flatten(1).norm(dim=1).mean().item() if prev_h is not None else float("nan")
        dh2 = (h - prev2_h).flatten(1).norm(dim=1).mean().item() if prev2_h is not None else float("nan")
        flips = (act != prev_act).float().mean().item() if prev_act is not None else float("nan")
        tv = (0.5 * (p - prev_p).abs().sum(-1)).mean().item() if prev_p is not None else float("nan")
        rows.append((k, ent, conf, flips, tv, h_norm, c_norm, dh1, dh2))
        prev2_h, prev_h, prev_p, prev_act = prev_h, h, p, act
    return rows


@torch.no_grad()
def rollout_diag(model, split, n, init_ticks, ticks, max_steps, device):
    args = argparse.Namespace(max_steps=max_steps, hard_max_steps=max_steps,
                              end_on_deadlock=True, train_files=None)
    env, levels = environment(args, split, n)
    env.reset(np.arange(n), list(levels[:n]))
    state = None
    actions = np.zeros((max_steps, n), dtype=np.uint8)
    pushed = np.zeros((max_steps, n), dtype=np.bool_)
    moved = np.zeros((max_steps, n), dtype=np.bool_)
    entropies = np.zeros((max_steps, n), dtype=np.float32)
    h_norms = np.zeros((max_steps, n), dtype=np.float32)
    c_norms = np.zeros((max_steps, n), dtype=np.float32)
    obs_hist = np.zeros((max_steps, n, 10, 10), dtype=np.uint8)
    steps_done = 0
    for t in range(max_steps):
        if env.done.all():
            break
        steps_done = t + 1
        obs_hist[t] = env.obs
        obs_t = torch.as_tensor(env.obs, device=device)
        logits, _, state = model(obs_t, state, ticks=ticks, init_ticks=init_ticks)
        lp = logits.log_softmax(-1)
        p = lp.exp()
        entropies[t] = -(p * lp).sum(-1).cpu().numpy()
        h_norms[t] = state[-2].float().flatten(1).norm(dim=1).cpu().numpy()
        c_norms[t] = state[-1].float().flatten(1).norm(dim=1).cpu().numpy()
        act = logits.argmax(1).cpu().numpy()
        actions[t] = act
        env.step(act)
        pushed[t] = env.pushed.astype(bool)
        moved[t] = env.moved.astype(bool)

    won = env.solved.astype(bool)
    dead = env.deadlocked.astype(bool) & ~won
    to = ~won & ~dead
    to_idx = np.flatnonzero(to)
    won_idx = np.flatnonzero(won)

    # Analyze timed-out episodes
    tail = min(60, steps_done)
    osc_rates, uniq_tail, max_revisit, since_push, blocked_tail = [], [], [], [], []
    cycle2, cycle_short, revisit3 = 0, 0, 0
    for i in to_idx:
        L = int(env.steps[i])
        a_tail = actions[max(0, L - tail):L, i]
        m_tail = moved[max(0, L - tail):L, i]
        p_all = pushed[:L, i]
        # Opposite-direction step fraction among consecutive moves in tail
        if len(a_tail) > 1:
            opp = (a_tail[1:] == (a_tail[:-1] ^ 1)).mean()
            osc_rates.append(float(opp))
        blocked_tail.append(float((~m_tail).mean()))
        push_steps = np.flatnonzero(p_all)
        since_push.append(L - 1 - int(push_steps[-1]) if len(push_steps) else L)
        hashes = [obs_hist[t, i].tobytes() for t in range(max(0, L - tail), L)]
        counts = Counter(hashes)
        uniq = len(counts)
        top_c = counts.most_common(1)[0][1]
        uniq_tail.append(uniq)
        max_revisit.append(top_c)
        if uniq <= 2:
            cycle2 += 1
        if uniq <= 6:
            cycle_short += 1
        if top_c >= 3:
            revisit3 += 1

    n_to = len(to_idx)
    return dict(
        n=n, solve=won.mean(), dead=dead.mean(), timeout=to.mean(), n_to=n_to,
        osc_opp=np.mean(osc_rates) if osc_rates else 0.0,
        blocked_tail=np.mean(blocked_tail) if blocked_tail else 0.0,
        cycle2=cycle2 / max(n_to, 1),
        cycle_short=cycle_short / max(n_to, 1),
        revisit3=revisit3 / max(n_to, 1),
        uniq_tail=np.mean(uniq_tail) if uniq_tail else 0.0,
        max_revisit=np.mean(max_revisit) if max_revisit else 0.0,
        since_push=np.mean(since_push) if since_push else 0.0,
        ent_won=float(entropies[:steps_done, won_idx].mean()) if len(won_idx) else float("nan"),
        ent_to=float(entropies[max(0, steps_done - tail):steps_done, to_idx].mean()) if n_to else float("nan"),
        h_start=float(h_norms[0, to_idx].mean()) if n_to else float("nan"),
        h_end=float(h_norms[steps_done - 1, to_idx].mean()) if n_to else float("nan"),
        c_start=float(c_norms[0, to_idx].mean()) if n_to else float("nan"),
        c_end=float(c_norms[steps_done - 1, to_idx].mean()) if n_to else float("nan"),
        to_obs_tail=obs_hist[steps_done - 1, to_idx] if n_to else np.zeros((0, 10, 10), dtype=np.uint8),
        init_obs=obs_hist[0],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--split", default="hard", choices=("boxoban", "medium", "hard"))
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--pairs", default="4:2,8:4,16:8,24:12,32:16")
    p.add_argument("--horizons", default="200,400,800")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, saved_args, it = load_drc(args.checkpoint, args.device)
    print(f"Loaded {args.checkpoint} (iter={it}, params={sum(x.numel() for x in model.parameters()):,}, "
          f"split={args.split}, n={args.n}, device={args.device})\n")

    # 1 & 2 & 4 (trajectory-level) across tick configs at base horizon 200
    pairs = parse_pairs(args.pairs)
    print("=== 1, 2, 4. TRAJECTORY DIAGNOSTICS ON TIMEOUTS (horizon=200, tail=last 60 moves) ===")
    print(f"{'ticks':>6} {'solve%':>7} {'dead%':>6} {'time%':>6} | "
          f"{'opp%':>5} {'blk%':>5} {'<=2st':>6} {'<=6st':>6} {'rev3+':>6} {'uniq':>5} {'noPush':>6} | "
          f"{'H_to':>5} {'||h||0->T':>11} {'||c||0->T':>11}")
    init_boards = None
    for init_t, mv_t in pairs:
        d = rollout_diag(model, args.split, args.n, init_t, mv_t, 200, args.device)
        if init_boards is None:
            init_boards = d["init_obs"]
        print(f"{f'{init_t}:{mv_t}':>6} {100*d['solve']:7.1f} {100*d['dead']:6.1f} {100*d['timeout']:6.1f} | "
              f"{100*d['osc_opp']:5.1f} {100*d['blocked_tail']:5.1f} {100*d['cycle2']:6.1f} "
              f"{100*d['cycle_short']:6.1f} {100*d['revisit3']:6.1f} {d['uniq_tail']:5.1f} {d['since_push']:6.1f} | "
              f"{d['ent_to']:5.3f} {d['h_start']:5.1f}->{d['h_end']:<5.1f} {d['c_start']:5.1f}->{d['c_end']:<5.1f}")

    # 3 & 4 (tick-by-tick convergence at t=0 across k=1..32)
    print("\n=== 3, 4. TICK-BY-TICK CONVERGENCE AT t=0 (k=1..32) ===")
    print(f"{'k':>3} {'H(pi)':>7} {'maxP':>7} {'flip%':>7} {'TV_k':>7} | {'||h||':>7} {'||c||':>7} {'||dh1||':>8} {'||dh2||':>8}")
    rows = tick_dynamics(model, init_boards, 32, args.device)
    for k, ent, conf, flips, tv, hn, cn, dh1, dh2 in rows:
        if k in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32):
            print(f"{k:3d} {ent:7.4f} {conf:7.4f} {100*flips:7.2f} {tv:7.4f} | {hn:7.2f} {cn:7.2f} {dh1:8.3f} {dh2:8.3f}")

    # 5. Move budget sweep (200 vs 400 vs 800) at 8:4 and 16:8
    horizons = [int(x) for x in args.horizons.split(",")]
    print("\n=== 5. MOVE BUDGET SWEEP (does doubling/quadrupling horizon recover timeouts?) ===")
    print(f"{'ticks':>6} {'horizon':>8} {'solve%':>8} {'dead%':>7} {'time%':>7} {'rev3+%':>7} {'noPush':>7}")
    for init_t, mv_t in ((8, 4), (16, 8)):
        for H in horizons:
            d = rollout_diag(model, args.split, args.n, init_t, mv_t, H, args.device)
            print(f"{f'{init_t}:{mv_t}':>6} {H:8d} {100*d['solve']:8.2f} {100*d['dead']:7.2f} "
                  f"{100*d['timeout']:7.2f} {100*d['revisit3']:7.1f} {d['since_push']:7.1f}")


if __name__ == "__main__":
    main()
