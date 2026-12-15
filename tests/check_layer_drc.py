"""Layer-aware DRC edits, including the global extrapolation regression check."""
import torch

from scripts.edit_drc import edit
from scripts.layer_drc import extrapolate
from zero.drc import DRC


@torch.no_grad()
def check(tied, separable):
    def fresh():
        return DRC(width=8, layers=3, tied=tied, separable=separable).eval()

    src, donor, out, ref = [fresh() for _ in range(4)]
    original = {k: p.clone() for k, p in src.state_dict().items()}
    ref.load_state_dict(original)
    edit(ref, donor=donor, mix=-.12)
    extrapolate(out, src, donor, {'all': .12})
    torch.testing.assert_close(out.state_dict(), ref.state_dict(), rtol=0, atol=0)

    # Exercise the order of precedence and check both bias and kernel rows.
    extrapolate(out, src, donor, {'all': .15, 'head': .25, 'policy': -.2, 'cell0': .3,
                                  'forget': .5, 'cell0.forget': .4, 'cell0.inject': 0.})
    for name, value in out.state_dict().items():
        x, y = original[name], donor.state_dict()[name]
        weight = .15
        if name.startswith('head.'):
            weight = .25
        if name.startswith('policy.'):
            weight = -.2
        if name.startswith('cells.0.'):
            weight = 0. if '.inject.' in name else .3
        expected = x + weight*(x-y)
        if '.gates.' in name or '.pw.' in name:
            alpha = .4 if name.startswith('cells.0.') else .5
            expected[8:16] = x[8:16] + alpha*(x[8:16]-y[8:16])
        torch.testing.assert_close(value, expected)
    extrapolate(out, src, donor, {})
    torch.testing.assert_close(src.state_dict(), original, atol=0, rtol=0)
    torch.testing.assert_close(out.state_dict(), original, atol=0, rtol=0)
    for invalid in [{'cell3': .2}, {'cell0.foo': 0.}, {'all': float('nan')}]:
        try:
            extrapolate(out, src, donor, invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    check(False, False)
    check(True, True)
    print("Layer, gate, precedence, global equivalence and source preservation OK")
