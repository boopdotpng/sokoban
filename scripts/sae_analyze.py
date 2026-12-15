"""Interpret a trained per-cell SAE on DRC activations.

1. Concept matching: for square-level concepts (cell contents, next agent-entry direction,
   next box push-off direction), find the SAE features that best detect them (F1 of
   "feature active") and compare with the best single raw channel (AUC).
2. "Lost" features: per move, max activation over cells. Which features separate states before
   vs after the point of no return within failed games? Plus a linear probe on all features.
3. Fatal move: features whose activation jumps most across the fatal push vs ordinary pushes.
4. HTML dashboard of top-activating boards for the most interesting features.

    python scripts/sae_analyze.py runs/interp/sae/m2048-k16.pt runs/interp/sae/eval.npz
"""
import argparse
import html
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sae_train import SAE

DIRN = "UDLR"
ARROW = "↑↓←→"


def load_sae(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    c = saved["config"]
    sd = saved["state"]
    sae = SAE(c["d"], c["m"], c["k"], c["prefixes"], sd["mu"], sd["sd"])
    sae.load_state_dict(sd)
    return sae.to(device).eval(), saved.get("report", {})


@torch.inference_mode()
def encode_all(sae, X, device, batch=65536):
    idx = np.empty((len(X), sae.k), np.int16)
    val = np.empty((len(X), sae.k), np.float16)
    for s in range(0, len(X), batch):
        x = torch.tensor(np.asarray(X[s:s + batch]), dtype=torch.float32, device=device)
        top = sae.pre(sae.normalize(x)).topk(sae.k, dim=-1)
        idx[s:s + batch] = top.indices.cpu().numpy()
        val[s:s + batch] = top.values.relu().cpu().numpy()
    return idx, val


def rank_auc(score, y):
    y = y.astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if not npos or not nneg:
        return None
    r = torch.as_tensor(score, dtype=torch.float64).argsort().argsort().numpy() + 1
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def dense(idx, val, rows, m):
    out = np.zeros((len(rows), m), np.float32)
    np.put_along_axis(out, idx[rows].astype(np.int64), val[rows].astype(np.float32), axis=1)
    return out


def concepts(d):
    fl, ap, pu = d["v_flags"], d["v_approach"], d["v_push"]
    box, goal, player = (fl & 4) > 0, (fl & 2) > 0, (fl & 8) > 0
    c = {
        "player": player, "box_off_goal": box & ~goal, "box_on_goal": box & goal,
        "empty_goal": goal & ~box & ~player, "empty_floor": ~goal & ~box & ~player,
        "agent_will_enter": ap >= 0, "box_will_be_pushed_off": pu >= 0,
        # Plan-like: a box will be pushed off this cell, but no box is here now.
        "future_box_path(no box now)": (pu >= 0) & ~box,
    }
    for k in range(4):
        c[f"agent_enters_{DIRN[k]}"] = ap == k
        c[f"box_pushed_{DIRN[k]}"] = pu == k
        c[f"future_box_path_{DIRN[k]}(no box now)"] = (pu == k) & ~box
    return c


def board_of(d, sel):
    """Rebuild 10x10 board flags for the vectors in sel (one move). Missing cells are walls."""
    b = np.ones(100, np.uint8)
    b[d["v_cell"][sel].astype(int)] = d["v_flags"][sel]
    return b


def render(board, act_cells, action, title):
    vmax = max(act_cells.max(), 1e-6)
    cells = []
    for c in range(100):
        f = board[c]
        a = act_cells[c] / vmax
        if f & 1:
            style, txt = "background:#333", ""
        else:
            style = f"background:rgba(255,120,0,{a:.2f})"
            txt = ("@" if f & 8 else "") + ("■" if f & 4 else "") + ("·" if (f & 2 and not f & 12) else "")
            if f & 2 and f & 4: txt = "▣"
        cells.append(f'<div class="c" style="{style}">{txt}</div>')
    return (f'<div class="b"><div class="t">{html.escape(title)} move {ARROW[action]}</div>'
            f'<div class="g">{"".join(cells)}</div></div>')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sae", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--auc-sample", type=int, default=150_000)
    ap.add_argument("--examples", type=int, default=6)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out_dir = args.out or args.sae.with_suffix("")
    out_dir.mkdir(parents=True, exist_ok=True)
    sae, train_report = load_sae(args.sae, args.device)
    m = sae.m
    d = np.load(args.data)
    X = d["X"]
    idx, val = encode_all(sae, X, args.device)
    n = len(idx)
    print(f"encoded {n:,} vectors, m={m}, k={sae.k}", flush=True)
    active = val > 0
    freq = np.bincount(idx[active].astype(np.int64), minlength=m) / n
    report = dict(sae=str(args.sae), train_report=train_report, n_vectors=n,
                  freq=dict(dead=int((freq == 0).sum()), lt_1e4=int((freq < 1e-4).sum()),
                            median=float(np.median(freq)), max=float(freq.max())))

    # 1. Concept matching.
    rng = np.random.default_rng(0)
    samp = np.sort(rng.choice(n, min(args.auc_sample, n), replace=False))
    Xs = np.asarray(X[samp]).astype(np.float32)
    Zs = dense(idx, val, samp, m)
    C = concepts(d)
    concept_rows = {}
    for name, y in C.items():
        npos = int(y.sum())
        if npos < 50:
            continue
        tp = np.bincount(idx[active & y[:, None]].astype(np.int64), minlength=m)
        nact = freq * n
        prec = np.where(nact > 0, tp / np.maximum(nact, 1), 0)
        rec = tp / npos
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-9), 0)
        best = np.argsort(-f1)[:3]
        ys = y[samp]
        feat_auc = {int(f): rank_auc(Zs[:, f], ys) for f in best}
        ch_auc = [rank_auc(Xs[:, j], ys) for j in range(Xs.shape[1])]
        ch_auc = [max(a, 1 - a) if a is not None else 0 for a in ch_auc]
        jbest = int(np.argmax(ch_auc))
        layer, part, ch = jbest // 64, "hc"[(jbest % 64) // 32], jbest % 32
        concept_rows[name] = dict(
            base_rate=float(y.mean()),
            top_features=[dict(f=int(f), f1=float(f1[f]), precision=float(prec[f]), recall=float(rec[f]),
                               auc=feat_auc[int(f)]) for f in best],
            best_raw_channel=dict(dim=jbest, name=f"L{layer}{part}[{ch}]", auc=float(ch_auc[jbest])))
    report["concepts"] = concept_rows

    # 2. Per-move aggregation: max over cells.
    rows = d["v_row"].astype(np.int64)
    n_moves = len(d["s_game"])
    flat = torch.zeros(n_moves * m)
    tgt = torch.as_tensor((rows[:, None] * m + idx.astype(np.int64)).ravel())
    flat.scatter_reduce_(0, tgt, torch.as_tensor(val.astype(np.float32).ravel()), reduce="amax")
    M = flat.view(n_moves, m).numpy()
    del flat, tgt
    lost, game, step = d["s_lost"], d["s_game"], d["s_step"]
    g_won, g_pnr = d["g_won"], d["g_pnr"]
    irrev_games = np.flatnonzero((~g_won) & (g_pnr >= 0))
    in_irrev = np.isin(game, irrev_games)
    valid = in_irrev & (lost >= 0)
    y = lost[valid] == 1
    Mi = M[valid]
    lost_auc = np.array([rank_auc(Mi[:, f], y) if Mi[:, f].any() else 0.5 for f in range(m)])
    order = np.argsort(-np.abs(lost_auc - 0.5))[:15]
    report["lost_features_within_failures"] = [
        dict(f=int(f), auc=float(lost_auc[f]), freq=float(freq[f])) for f in order]
    # Linear probe on all features, split by game.
    test_games = set(rng.choice(irrev_games, len(irrev_games) // 4, replace=False).tolist())
    gv = game[valid]
    te = np.array([g in test_games for g in gv])
    x = torch.tensor(np.log1p(Mi))
    w = torch.zeros(m, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.02)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[~te] @ w + b, yt[~te]) + 1e-3 * w.abs().sum()
        loss.backward(); opt.step()
    with torch.no_grad():
        s = (x[te] @ w + b).numpy()
    report["lost_probe_on_features_auc_heldout_games"] = rank_auc(s, y[te])
    nz = torch.argsort(-w.detach().abs())[:10]
    report["lost_probe_top_weights"] = [dict(f=int(f), w=float(w[f])) for f in nz]

    # 3. Fatal-move jump vs ordinary pushes in won games.
    row_of = {(int(g), int(t)): r for r, (g, t) in enumerate(zip(game, step))}
    jumps = []
    for g in irrev_games:
        p = int(g_pnr[g])
        if (g, p) in row_of and (g, p - 1) in row_of:
            jumps.append(M[row_of[(g, p)]] - M[row_of[(g, p - 1)]])
    jumps = np.array(jumps)
    won_games = set(np.flatnonzero(g_won).tolist())
    vg = d["v_game"]
    push_rows = []
    for r in range(1, n_moves):
        if game[r] in won_games and game[r - 1] == game[r] and step[r] == step[r - 1] + 1:
            push_rows.append(r)
    push_rows = np.array(push_rows)
    # Only true pushes: box layout changed. Use per-move count of box cells' positions.
    box_hash = np.zeros(n_moves, np.int64)
    np.add.at(box_hash, rows, ((d["v_flags"] & 4) > 0) * (d["v_cell"].astype(np.int64) + 1) ** 2)
    push_rows = push_rows[box_hash[push_rows] != box_hash[push_rows - 1]]
    ordinary = M[push_rows] - M[push_rows - 1]
    diff = jumps.mean(0) - ordinary.mean(0)
    pooled_sd = np.sqrt(0.5 * (jumps.var(0) + ordinary.var(0))) + 1e-6
    eff = diff / pooled_sd
    order_f = np.argsort(-np.abs(eff))[:10]
    report["fatal_move_features"] = [dict(f=int(f), effect_size=float(eff[f]), fatal_mean_jump=float(jumps.mean(0)[f]),
                                          push_mean_jump=float(ordinary.mean(0)[f])) for f in order_f]
    report["n_fatal"], report["n_ordinary_pushes"] = len(jumps), len(push_rows)

    # 4. Dashboard.
    show = []
    for name in ["player", "box_off_goal", "empty_goal", "future_box_path(no box now)",
                 *[f"future_box_path_{c}(no box now)" for c in DIRN], *[f"agent_enters_{c}" for c in DIRN]]:
        if name in concept_rows:
            show.append((f"concept: {name}", concept_rows[name]["top_features"][0]["f"]))
    for r in report["lost_features_within_failures"][:5]:
        show.append((f"lost-detector (AUC {r['auc']:.2f})", r["f"]))
    for r in report["fatal_move_features"][:4]:
        show.append((f"fatal-move (effect {r['effect_size']:+.2f})", r["f"]))
    seen, uniq = set(), []
    for lab, f in show:
        if f not in seen:
            seen.add(f); uniq.append((lab, f))
    starts = np.searchsorted(rows, np.arange(n_moves))
    ends = np.searchsorted(rows, np.arange(n_moves), side="right")
    parts = []
    for lab, f in uniq:
        top_moves = np.argsort(-M[:, f])
        picked, games_used = [], set()
        for r in top_moves:
            if game[r] in games_used: continue
            games_used.add(game[r]); picked.append(r)
            if len(picked) >= args.examples: break
        boards = []
        for r in picked:
            sel = np.arange(starts[r], ends[r])
            hit = (idx[sel] == f)
            acts = np.zeros(100, np.float32)
            acts[d["v_cell"][sel].astype(int)] = (val[sel].astype(np.float32) * hit).sum(1)
            status = "won" if g_won[game[r]] else ("lost" if lost[r] == 1 else "pre-PNR" if g_pnr[game[r]] >= 0 else "looping")
            boards.append(render(board_of(d, sel), acts, int(d["s_action"][r]),
                                 f"g{game[r]} t{step[r]} {status}"))
        parts.append(f'<h3>feature {f} — {html.escape(lab)} — freq {freq[f]:.4f}</h3><div class="row">{"".join(boards)}</div>')
    css = """body{font-family:system-ui;background:#111;color:#ddd} .row{display:flex;flex-wrap:wrap;gap:12px}
.b{background:#1b1b1b;padding:6px;border-radius:6px} .t{font-size:11px;margin-bottom:4px}
.g{display:grid;grid-template-columns:repeat(10,22px);grid-auto-rows:22px;gap:1px}
.c{display:flex;align-items:center;justify-content:center;font-size:13px;color:#fff;border:1px solid #2a2a2a}"""
    page = (f"<html><head><meta charset='utf-8'><style>{css}</style></head><body><h2>SAE features: {args.sae.name}</h2>"
            "<p>Orange = feature activation per cell. @ player, ■ box, · goal, ▣ box on goal, dark = wall. "
            "Arrow = move the model chose.</p>" + "".join(parts) + "</body></html>")
    (out_dir / "features.html").write_text(page)
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "train_report"}, indent=1))
    print(f"wrote {out_dir/'features.html'}")


if __name__ == "__main__":
    main()
