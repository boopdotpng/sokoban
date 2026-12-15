# sokoban

Small recurrent nets that learn Sokoban from scratch with PPO (no solver labels, no search), plus interpretability work on how they plan.

```
make            # build the C++ sim + solver
make data       # download Boxoban, generate datasets (scripts/get_data.sh)
make serve      # viewer at http://127.0.0.1:8000
```

## Layout

- `sim/` C++ simulator + optimal solver, `soko/` Python rules, generator, bindings
- `viewer/` browser viewer: play levels, watch agents (`serve.py`)
- `drc/` ConvLSTM agent (best model): `python -m drc.train`, `python -m drc.eval`
- `loop/` looped transformer with CUDA megakernels, `d4drc/` D4-equivariant DRC
- `blind/` older agents that see the board once and play from memory
- `interp/` weight edits, tracing, failure anatomy, SAEs
- `scripts/` dataset generation, `docs/` writeups, `results/` interp summaries

## Weights

`weights/<arch>/<run>/model.pt` (weights + args), with `metrics.jsonl.gz` training curves.

| | params | hard |
|---|---:|---:|
| `drc/unfiltered` | 353k | 21% |
| `drc/medium` (best) | 353k | 55% |
| `drc/edits/*` | 353k | up to 59.5% |
| `loop/{unfiltered,medium,medium-8tick}` | 77k | 16–37% |
| `d4drc/two-stage` | 98k | 65% |
| `blind/*` | 180–270k | — |

Hard = greedy single pass on Boxoban hard (never trained on). Load with `drc.model.load_drc`, `loop.model.load_loop`, `d4drc.model.load_d4drc`.

## Docs

[ROADMAP](docs/ROADMAP.md) · [DRC](docs/DRC.md) · [weight edits](docs/WEIGHT_EDITS.md) · interp: [DRC](docs/INTERP.md), [loop](docs/INTERP_LOOP.md), [D4DRC](docs/INTERP_D4DRC.md) · [blind agents](docs/BLIND.md) · [sim spec](docs/SPEC.md)
