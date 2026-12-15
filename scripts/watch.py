"""Compact terminal monitor for local and remote Sokoban metrics."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import harmonic_mean, mean


def fetch(run, host):
    path = f"runs/{run}/metrics.jsonl"
    if host == "local":
        return Path(path).read_text(), "", ""
    # Preserve every evaluation for per-stage start/best, but bound training history.
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", run):
        raise ValueError("invalid run name")
    cmd = (f"cd ~/sokoban && awk '/config|eval/ {{print; next}} "
           f"{{hist[NR%500]=$0; ix[NR%500]=NR}} "
           f"END {{for(i=NR-499;i<=NR;i++) if(i>0 && ix[i%500]==i) print hist[i%500]}}' {path}; echo @@; "
           "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
           f"--format=csv,noheader,nounits; echo @@; tail -1 {run}.log 2>/dev/null || true")
    proc = subprocess.run(["ssh", "-oBatchMode=yes", "-oConnectTimeout=8", "--", host, cmd],
                          capture_output=True, text=True, timeout=15)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip())
    data, gpu, last = proc.stdout.split("@@\n", 2)
    return data, gpu.strip(), last.strip()


def spark(values, n):
    if not values:
        return ""
    # Average within each column so short spikes aren't sampled away.
    m = min(n, len(values))
    y = [mean(values[i*len(values)//m:(i+1)*len(values)//m]) for i in range(m)]
    lo, hi = min(y), max(y)
    return "".join("▁▂▃▄▅▆▇█"[round(7*(v-lo)/(hi-lo or 1))] for v in y)


def render(run, host, data, gpu="", last="", width=96, color=False):
    rows = [json.loads(s) for s in data.splitlines() if s.startswith("{") and s.endswith("}")]
    if not rows:
        return "Waiting for metrics", False
    # The remote reader sends evaluations before the rolling training window.
    rows.sort(key=lambda r: (r.get("iter", r.get("round", -1)), "eval" in r))
    head = rows[0]
    args = head["args"]
    train = [r for r in rows if "loss" in r]
    tests = [r for r in rows if "eval" in r]
    latest = rows[-1]
    stage = latest.get("stage")
    if stage:
        tests = [r for r in tests if r["stage"] == stage]
        train = [r for r in train if r["stage"] == stage]
    it = latest.get("iter", latest.get("round", 0))
    end = args.get("iters", args.get("rounds", 1))
    done = it == end and "eval" in latest
    elapsed = latest.get("min", 0) * 60
    age = max(0, time.time() - latest.get("time", time.time()))
    status = "COMPLETE" if done else (f"NO UPDATE {age:.0f}s" if age > 60 else "IN PROGRESS")
    width = min(width, 116)
    mint, sky, violet, gold, coral, muted = 79, 81, 141, 215, 210, 245
    out = []

    def line(*parts):
        # Clip text before adding ANSI escapes. Treat all remote strings as plain text.
        room, row = width, ""
        for part in parts:
            text, tone = part if isinstance(part, tuple) else (part, None)
            text = "".join(c for c in text if c.isprintable())[:room]
            room -= len(text)
            if color and tone and text:
                weight = "1;" if tone != muted else ""
                text = f"\033[{weight}38;5;{tone}m{text}\033[0m"
            row += text
        out.append(row)

    def section(title, detail):
        line((" ── ", muted), (title, sky), "  ", detail, (" " + "─" * width, muted))

    def bar(value, length, tone):
        fill = round(value * length)
        return ("━" * fill, tone), ("─" * (length - fill), muted)

    d4 = head["config"] == "d4_si"
    drc = head["config"] in ("drc", "soko_loop", "d4drc")
    ppo = head["config"] == "ppo"
    rl = ppo or head["config"] == "grpo"
    badge = mint if done else gold if age > 60 else sky
    title = "D4-SI" if d4 else head["config"].upper() if rl or drc else "PRETRAIN"
    if latest.get("bf16", args.get("bf16")):
        title += " · BF16"
    if args.get("megakernel"):
        title += " · MEGAKERNEL"
    elif args.get("fast"):
        title += " · CUDA-FAST"
    line((" ◆ SOKOBAN ", violet), (f" {title}  ", sky), (f"● {status}", badge),
         f"   {run}", (f"  /  {host}   ·   {head.get('params', 0):,} params", muted))
    eta = f"   ~{elapsed*(end-it)/it:.0f}s left" if it and not done else ""
    prefix = f" {it:,}/{end:,}  {it/end:.1%}  "
    suffix = f"  {elapsed:.0f}s elapsed{eta}"
    line(prefix, *bar(it/end, max(0, width-len(prefix)-len(suffix)-1), badge), (suffix, muted))
    if gpu and gpu.count(",") == 4:
        try:
            u, used, total, temp, power = map(float, gpu.split(","))
            line((" GPU  ", sky), f"{u:3.0f}%  ", *bar(u/100, 12, sky),
                 f"   {used/1024:.1f}/{total/1024:.0f} GiB   {temp:.0f}°C   {power:.0f} W")
        except ValueError:
            line((" GPU telemetry unavailable", muted))
    window = train[-20:]

    def headings():
        line(("  Metric             Latest   Mean %2d    Trend · own scale" % len(window), muted))

    def metric(name, key, tone, fmt=".1%"):
        values = [r[key] for r in train]
        line(f"  {name:<16}", (f"{values[-1]:>9{fmt}}", tone),
             f" {mean(values[-20:]):>9{fmt}}    ", (spark(values, max(1, width-42)), tone))

    if d4:
        line((" D4 Self-Improve   ", violet), f"{args['dataset']} ({args['mode']})   ·   "
             f"{args['boards']} boards × 8 D4   ·   {args['init_ticks']}/{args['ticks']} ticks")
        if tests:
            e = tests[-1]["eval"]
            section("EVAL", f"{args['eval_n']} valid / {args['hard_eval_n']} hard   ·   round {tests[-1]['round']}")
            line("  Valid 1x ", (f"{e['valid_1x']:.1%}", mint), "   D4 ", (f"{e['valid_d4']:.1%}", sky),
                 f"   best 1x {max(r['eval']['valid_1x'] for r in tests):.1%}")
            line("  Hard  1x ", (f"{e['hard_1x']:.1%}", mint), "   avg ", (f"{e['hard_avg']:.1%}", sky),
                 "   D4 ", (f"{e['hard_d4']:.1%}", violet),
                 f"   gap +{e['hard_d4_gap']:.1%}   move1_div {e['hard_move1_div']:.1%}")
            line("  Distant  ", (f"{e['distant']:.1%}", violet), f"   TV {e['distant_tv']:.4f}")
        if train:
            section("ROUNDS", f"round {train[-1]['round']}   ·   {train[-1]['examples']} examples   ·   lr {train[-1]['lr']:.1e}")
            headings()
            metric("Train 1x", "solve_1x", mint)
            metric("Train D4", "solve_d4", sky)
            metric("D4 gap", "d4_gap", violet)
            metric("Move1 div", "move1_div", gold)
            metric("BC loss", "loss", gold, ".4f")
            metric("BC acc", "acc", mint)
            metric("Entropy", "entropy", violet, ".3f")
    elif drc:
        line((" Live board   ", violet), f"{latest.get('name', args['dataset'])}   ·   "
             f"{args['envs']} envs × {args['unroll']} moves   ·   {args['init_ticks']}/{args['ticks']} ticks")
        if head["config"] in ("soko_loop", "d4drc"):
            if head["config"] == "soko_loop":
                boards = "GPU" if args.get("megakernel") and args.get("gpu_boards") else "CPU"
                update = "CUDA BPTT" if args.get("cuda_bptt") else ("compiled" if args.get("compile") else "PyTorch")
            else:
                boards = "GPU" if args.get("fast") else "CPU"
                update = "Fused CUDA BPTT" if args.get("fast") else ("compiled" if args.get("compile") else "PyTorch")
            epochs = "epoch" if args["epochs"] == 1 else "epochs"
            line((" Training     ", violet), f"{args['epochs']} PPO {epochs} · {args['minibatches']} minibatches"
                 f" · {boards} boards · {update}")
            if window:
                rate = harmonic_mean(r["moves_s"] for r in window)
                line((" Throughput   ", sky), (f"{rate:,.0f} moves/s", mint), f" over {len(window)} updates")
            if window and all("rollout_s" in r and "update_ms" in r for r in window):
                roll = harmonic_mean(r["rollout_s"] for r in window)
                ms = mean(r["update_ms"] for r in window)
                line((" Breakdown    ", sky), f"rollout {roll:,.0f} moves/s · update {ms:,.1f} ms")
            elif window and all("rollout_ms" in r and "update_ms" in r for r in window):
                rms = mean(r["rollout_ms"] for r in window)
                ums = mean(r["update_ms"] for r in window)
                line((" Breakdown    ", sky), f"rollout {rms:,.1f} ms · update {ums:,.1f} ms")
        if tests:
            e = tests[-1]["eval"]
            section("GREEDY", f"{args['eval_n']} validation boards   ·   update {tests[-1]['iter']}")
            line("  Valid ", (f"{e['greedy']:.1%}", mint), f"   best {max(r['eval']['greedy'] for r in tests):.1%}",
                 (f"   deadlocks {e['dead']:.1%}", coral), (f"   timeouts {e['timeout']:.1%}", gold))
            moves = lambda x: "—" if x is None else f"{x:.1f}"
            line("  Hard ", (f"{e['hard']:.1%}", sky),
                 f"   moves per win   valid {moves(e['win_moves'])}   hard {moves(e['hard_win_moves'])}")
            line("  Distant ", (f"{e['distant']:.1%}", violet), f"   TV {e['distant_tv']:.4f}   ·   56 pairs")
        if train:
            section("RECURRENT PPO", f"{train[-1]['transitions']:,} moves   ·   {train[-1]['moves_s']:,.0f} moves/s")
            headings()
            metric("Episodes", "episodes", sky, ".0f")
            metric("Solved", "solve", mint)
            metric("Mean return", "mean_return", sky, ".3f")
            metric("Entropy (nats)", "entropy", violet, ".3f")
            metric("Outside clip", "clip", gold)
            metric("Critic MSE", "value_mse", sky, ".5f")
            metric("Explained var", "explained", violet, ".3f")
    elif rl:
        batch = args["groups"] * args["group"]
        if stage:
            line((f" {stage}/{head['stages']}  {latest['name']}   ", violet),
                 f"{latest['groups']} boards × {args['group']} tries   ·   {latest['steps']} moves max")
        elif not head.get("stages"):
            line((" One box  ", violet), f"{args['groups']} boards × {args['group']} tries   ·   {args['steps']} moves max")
        if args.get("think") or args.get("efficiency"):
            line((" Policy   ", sky), f"{args.get('think', 0)} extra passes   ·   speed weight {args.get('efficiency', 0):g}")
        penalty = args.get("deadlock_penalty", 0)
        if penalty:
            line((" Deadlocking push  ", coral), f"−{penalty:g} advantage on final move")
        if tests:
            tries = f"{args['group']} samples + greedy" if stage else "one try each"
            section("RL HOLDOUT", f"{head['eval_n']} boards  ·  {tries}  ·  update {tests[-1]['iter']}")
            if stage:
                check = tests[-1]
                passed = check["eval"]["passed"]
                line(("  Passed  ", violet), (f"{passed:6.1%}", mint if passed >= head['target'] else gold),
                     f"   ≥5/8 wins   ·   target {head['target']:.0%}   ·   streak {check['streak']}/{head['checks']}")
            for key, tone in (("sampled", mint), ("greedy", sky)):
                values = [r["eval"][key] for r in tests]
                latest_score = values[-1]
                delta = 100 * (latest_score - values[0])
                line(f"  {key.title():<8}", (f"{latest_score:7.1%}  ", tone),
                     *bar(latest_score, min(34, max(0, width-61)), tone),
                     (f"  {delta:+5.1f}pp", mint if delta >= 0 else coral),
                     (f"   start {values[0]:.1%}   best {max(values):.1%}", muted))
            scores = tests[-1]["eval"]
            if "both_goals" in scores:
                section("GOAL USE", f"greedy   ·   {scores['goal_rooms']} paired rooms")
                line("  Normal ", (f"{scores['greedy']:.1%}", mint), "   Hidden ",
                     (f"{scores['hidden']:.1%}", gold), "   Scrambled ", (f"{scores['scrambled']:.1%}", gold))
                line("  Both layouts ", (f"{scores['both_goals']:.1%}", violet),
                     "   Distant first moves ", (f"{scores['distant']:.1%}", sky))
                line(("  Memory 96   ", sky), f"boxes {scores['boxes96']:.1%}   goals {scores['goals96']:.1%}   player {scores['player96']:.1%}")
            if scores.get("win_moves") is not None:
                line(("  Greedy wins   ", sky), f"{scores['win_moves']:.1f} moves on average")
            if "sampled_dead" in scores:
                line("  Sampled   ", (f"deadlocks {scores['sampled_dead']:.1%}", coral),
                     (f"    timeouts {scores['sampled_timeout']:.1%}", gold))
        if train:
            rate = train[-1]["transitions"] / max(elapsed, .001)
            attempts = train[-1].get("attempts", batch*it)
            section("ROLLOUTS", f"{attempts:,} tries  ·  {train[-1]['transitions']:,} moves  ·  {rate:,.0f} moves/s")
            headings()
            metric("Solved", "solve", mint)
            if stage:
                metric("Passed rooms", "passed", sky)
            else:
                metric("Any win", "any_win", sky)
            metric("Mixed groups", "mixed", violet)
            metric("Deadlocked", "dead", coral)
            metric("Timed out", "timeout", gold)
            metric("Blocked moves", "blocked", gold)
            metric("Moves/attempt", "moves", sky, ".1f")
            section("LEARNING", "policy & memory")
            if ppo:
                metric("Passes/move", "depth", sky, ".2f")
                metric("Win estimate", "value", mint)
                metric("Brier score", "brier", violet, ".4f")
                metric("Critic MSE", "value_mse", sky, ".5f")
                line(("  Thinking    ", sky), f"cap {args['depth']}   budget {args['budget']:g}   cost/extra pass {train[-1]['price']:.6f}")
            else:
                metric("Rules accuracy", "rules", mint, ".2%")
            metric("Outside clip", "clip", gold, ".2%")
            metric("Entropy (nats)", "entropy", violet, ".3f")
            if not ppo and not any(r["mixed"] for r in window):
                line((" No mixed groups recently. No relative win signal.", gold))
    else:
        section("TRAINING", f"batch {args.get('batch')}  ·  up to {args.get('steps')} moves")
        if train:
            headings()
            metric("Loss", "loss", gold, ".5f")
            metric("Accuracy", "acc", mint, ".3%")
        if tests:
            e = tests[-1]["eval"]
            section("VALIDATION", f"update {tests[-1]['iter']}")
            line("  Accuracy  ", (f"{e['acc']:.3%}", mint))
            if "perfect" in e:
                line("  Final move  ", (f"{e['last']:.2%}", sky), "   Perfect trajectories  ",
                     (f"{e['perfect']:.2%}", violet))
            if "pairs" in e:
                section("MEMORY", "both scenarios correct")
                for k, v in e["pairs"].items():
                    line(f"  {k:>3} moves  ", (f"{v:6.1%}  ", mint), *bar(v, max(0, width-23), mint))
    if last and not last.startswith("{"):
        line((last, muted))
    return "\n".join(out), done


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?", default="ponder-1")
    p.add_argument("host", nargs="?", default="vast5090", help="SSH alias or local")
    p.add_argument("--once", action="store_true")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    args = p.parse_args()
    tty = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    color = args.color == "always" or (args.color == "auto" and tty and "NO_COLOR" not in os.environ)
    while True:
        try:
            screen, done = render(args.run, args.host, *fetch(args.run, args.host),
                                  width=shutil.get_terminal_size((96, 24)).columns, color=color)
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            if args.once:
                sys.exit(str(exc))
            screen, done = f"{exc}\nRetrying in 3s", False
            screen = "".join(c for c in screen if c.isprintable() or c == "\n")
        print(("\033[H\033[2J" if tty and not args.once else "") + screen, flush=True)
        if done or args.once:
            return
        time.sleep(3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
