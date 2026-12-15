"""Check that inference edits have their intended effect across recurrent moves."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.edit_drc import edit, export, orient, rollout
from soko.env import SokobanEnv
from zero.drc import DRC, FORWARD, augment, load_drc


@torch.inference_mode()
def symmetry():
    for separable in (False, True):
        model = DRC(width=8, layers=2, tied=separable, separable=separable)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        boards = np.random.default_rng(4).integers(0, 8, (3, 5, 10, 10), dtype=np.uint8)
        boards[:, :, 3, 5] |= 8
        for sym in range(8):
            model.load_state_dict(original)
            state = None
            expected = []
            for obs in boards:
                rotated = augment(obs, np.full(len(obs), sym))
                logits, value, state = model(torch.from_numpy(rotated), state)
                expected.append((logits[:, FORWARD[sym]], value))
            orient(model, sym)
            state = None
            for obs, (policy, v) in zip(boards, expected):
                logits, value, state = model(torch.from_numpy(obs), state)
                torch.testing.assert_close(logits, policy)
                torch.testing.assert_close(value, v)


@torch.inference_mode()
def edits():
    model = DRC(width=8)
    donor = DRC(width=8)
    original = {k: v.clone() for k, v in model.state_dict().items()}
    edit(model, wall=.9, forget=.1, write=1.1, gain=.5, donor=donor, mix=-.12)
    for key, old in original.items():
        expected = old + .12 * (old - donor.state_dict()[key])
        if key == 'encoder.0.weight':
            expected[:, 0] *= .9
        if key.endswith('gates.bias'):
            expected[8:16] += .1
        if key.endswith('gates.weight'):
            expected[24:] *= 1.1
        if key.startswith('policy.'):
            expected *= .5
        torch.testing.assert_close(model.state_dict()[key], expected)

    # Match the exact sample stream, including the transitions after the opening.
    model.load_state_dict(original)
    env = SokobanEnv(5, max_steps=40)
    env.add_level(['##########', '#        #', '#  .  $  #', '#   @    #',
                   '#        #', '#        #', '#        #', '#        #',
                   '#        #', '##########'])
    noise = np.random.default_rng(11).gumbel(size=(20, 5, 4))
    levels = np.zeros(5, dtype=int)
    before = rollout(model, env, levels, 'cpu', noise, 2., 20)
    edit(model, gain=.5)
    after = rollout(model, env, levels, 'cpu', noise, 1., 20)
    np.testing.assert_array_equal(before, after)


def roundtrip():
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d)/'source.pt', Path(d)/'edit.pt'
        model = DRC(width=8)
        torch.save(dict(args=dict(width=8, ticks=3, init_ticks=8), model=model.state_dict(),
                        iter=1, optimizer={}), src)
        args = SimpleNamespace(source=src, output=out, donor=None, mix=0., sym=0, wall=.9,
                               box=1., goal=1., player=1., gain=1., forget=0., write=1.)
        export(args)
        reloaded = load_drc(out, 'cpu')[0]
        torch.testing.assert_close(reloaded.encoder[0].weight[:, 0], model.encoder[0].weight[:, 0]*.9)
        assert 'optimizer' not in torch.load(out, weights_only=True)
        args.output = src
        try:
            export(args)
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote the input")


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(4)
    symmetry()
    edits()
    roundtrip()
    print("Weight edits, recurrent D4 symmetry, sampling and checkpoint safety OK")
