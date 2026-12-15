# sokoban

Small recurrent nets that learn Sokoban from scratch with PPO (no solver labels, no search), plus interpretability work on how they plan.

```
make            # build the C++ sim + solver
make test       # sim, viewer engine, solver, deadlock checks
make serve      # viewer at http://127.0.0.1:8000
```

Levels: `git clone --depth 1 https://github.com/deepmind/boxoban-levels data/boxoban-levels`

## Layout

- `sim/` C++ simulator and optimal solver, `soko/` Python reference and bindings
- `viewer/` browser viewer: play levels, watch agents
- `zero/` DRC (ConvLSTM) training, plus the older blind agents
- `loop/` looped-transformer agent (CUDA megakernel), `d4drc/` D4-equivariant DRC
- `scripts/` eval, weight edits, interp, `tests/` checks
- `docs/` writeups, `results/` interp summaries

## Weights

`weights/<arch>/<run>/model.pt` (slim: weights + args), with `metrics.jsonl.gz` training curves.

| | params | hard |
|---|---:|---:|
| `drc/unfiltered` | 353k | 21% |
| `drc/medium` (best) | 353k | 55% |
| `drc/edits/*` | 353k | up to 59.5% |
| `loop/{unfiltered,medium,medium-8tick}` | 77k | 16–37% |
| `d4drc/two-stage` | 98k | 65% |
| `blind/*` | 180–270k | — |

Hard = greedy single pass on Boxoban hard (never trained on). Load with `zero.drc.load_drc`, `loop.model.load_loop`, `d4drc.model.load_d4drc`.

## Docs

[ROADMAP](docs/ROADMAP.md) · [DRC](docs/DRC.md) · [weight edits](docs/WEIGHT_EDITS.md) · interp: [DRC](docs/INTERP.md), [loop](docs/INTERP_LOOP.md), [D4DRC](docs/INTERP_D4DRC.md) · [blind agents](docs/BLIND.md) · [sim spec](docs/SPEC.md)
