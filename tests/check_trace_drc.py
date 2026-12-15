"""Check tick probes and intervention replay against independent greedy runs."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from scripts.inspect_moves import trace
from scripts.layer_drc import extrapolate
from scripts.trace_drc import compare, environment
from zero.drc import load_drc


@torch.inference_mode()
def check():
    paths = [Path('data/boxoban-levels/hard/001.txt')]
    levels = np.array([530, 691, 579, 616, 614])
    original = load_drc('weights/drc/medium/model.pt', 'cpu')[0]
    edited = deepcopy(original)
    donor = load_drc('weights/drc/unfiltered/model.pt', 'cpu')[0]
    extrapolate(edited, original, donor, {'all': .12, 'encoder': 0})
    rows = compare([original, edited], paths, levels, 'cpu', forks=True)['rows']
    assert rows[0]['first'] == 9 and rows[0]['wins'] == [False, True]
    assert rows[0]['patch']['finish'] == {'control': False, 'swap': True, 'action': False}
    for r in rows:
        assert r['patch']['finish']['control'] == r['wins'][0]
    for i, model in enumerate([original, edited]):
        boards = trace(model, paths, levels)
        env = environment(paths, levels)
        state = None
        for t in range(max(len(b['frames']) for b in boards)):
            logits, _, state = model(torch.tensor(env.obs), state)
            p = logits.softmax(1).numpy()
            for j in np.flatnonzero(env.done == 0):
                frame = boards[j]['frames'][t]
                np.testing.assert_array_equal(frame['board'], env.obs[j].ravel())
                np.testing.assert_allclose(frame['ticks'][-1]['p'], p[j], atol=1e-6)
            env.step(logits.argmax(1).numpy())
        np.testing.assert_array_equal(env.solved, [r['wins'][i] for r in rows])


if __name__ == '__main__':
    torch.set_num_threads(1)
    check()
    print('Tick probes, shared-prefix memory swaps, forced moves and replay controls OK')
