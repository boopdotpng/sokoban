"""Run with python -m tests.check_ppo on CPU or CUDA."""
import numpy as np
import torch

from zero.ppo import Planner, compute_price, gae, halt_log_probs, replay, update
from zero.rl import play, make_game

torch.set_num_threads(2)
torch.manual_seed(34)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
cuda = device == 'cuda'
logits = torch.zeros(1, 2)
torch.testing.assert_close(halt_log_probs(logits).exp(), torch.tensor([[.5, .25, .25]]))
v = torch.tensor([[.2,.4],[.7,.3],[.3,.8]])
live = torch.tensor([[1,1],[1,1],[0,1]], dtype=torch.bool)
wins = torch.tensor([1,0])
torch.testing.assert_close(gae(v,wins,live,1.), (wins-v)*live)
torch.testing.assert_close(gae(v,wins,live,0.), torch.tensor([[.5,-.1],[.3,.5],[0.,-.8]]))
assert compute_price(1,None,5000,8,4)==compute_price(2,2000,3000,3,4)==0
assert 0 < compute_price(2,2000,3000,6,4) < compute_price(2,2000,4000,6,4)
a = Planner(dict(attention=True)).to(device,memory_format=torch.channels_last)
env = make_game(8,11)
r = play(a, env, np.arange(8), device)
assert r['depths'].min()>=1 and r['depths'].max()<=8 and r['depths'].unique().numel()>1
with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16,enabled=cuda,cache_enabled=False):
    choices = (r['depths']-1)*4+r['actions']
    for j in range(len(r['starts'][0])):
        sl = slice(j*8,(j+1)*8)
        ids = torch.arange(8,device=device)
        logp,val,_ = replay(a,r['board'],r['starts'],choices[sl],torch.full_like(ids,j),ids)
        torch.testing.assert_close(logp,r['old'][sl],atol=.002,rtol=.002)
        torch.testing.assert_close(val,r['values'][sl],atol=.002,rtol=.002)
    assert r['starts'][1][1].abs().max()>0
    world = a.grid.encode(r['board'])
    plan = torch.zeros_like(world)
    early = a.decide(world,plan,replay=torch.zeros(8,dtype=torch.long,device=device))
    a.depth = 1
    single = a.decide(world,plan,greedy=True)
    torch.testing.assert_close(early[0],single[0])
    torch.testing.assert_close(early[4],single[4])
    a.depth = 8
    assert not torch.equal(a.decide(world,early[0],True)[0],early[0])
    assert not torch.equal(r['actions'],play(a,env,np.arange(8),device)['actions'])
before = a.halt_bias.item()
# A rollout with no successes still trains the critic.
r['wins'].zero_()
stats = update(a,torch.optim.AdamW(a.parameters()),r,0.,cuda)
assert np.isfinite(list(stats.values())).all() and stats['brier']>0
assert a.halt_bias.item()!=before and a.readout.weight.grad[-1].abs().sum()>0
with torch.no_grad():
    a.halt_bias.fill_(50.)
    assert play(a,env,np.arange(8),device)['depths'].eq(1).all()
    a.halt_bias.fill_(-50.)
    assert play(a,env,np.arange(8),device)['depths'].eq(8).all()
print(device, 'passed GAE, budget, adaptive stops, persistent state, PPO replay and all-loss gradients')
