"""Recurrent actor-critic. One PPO action is (number of reasoning passes, move)."""
import torch
from torch import nn
from torch.nn import functional as F

from blind.model import Grid, BoardAttention


def halt_log_probs(logits):
    """Bernoulli hazards. At the cap stopping is mandatory, with log probability 0."""
    cont = F.pad(F.logsigmoid(-logits).cumsum(-1), (1, 0))
    return cont + F.pad(F.logsigmoid(logits), (0, 1))


def compute_price(stage, streak_start, iteration, mean_depth, budget):
    # The first promotion unlocks a soft average compute constraint.
    if stage == 1 or streak_start is None:
        return 0.
    ramp = min(1., max(0., (iteration - streak_start) / 2000))
    return .001 * ramp * min(1., max(0., (mean_depth - budget) / 2))


class Planner(nn.Module):
    def __init__(self, architecture, depth=8, fixed=False):
        super().__init__()
        self.grid = Grid(**architecture)
        self.depth, self.fixed = depth, fixed
        self.local = nn.Conv2d(64, 128, 3, padding=1)
        self.attend = BoardAttention(64)
        # Six independent spatial attention maps and their scalar values.
        self.readout = nn.Linear(64, 12)
        self.halt_bias = nn.Parameter(torch.tensor(-1.2))
        self.graphs = {}

    def decide(self, world, plan, greedy=False, replay=None):
        # Keep pretrained spatial features BEFORE global max pooling.
        evidence = world
        for layer in self.grid.read:
            if isinstance(layer, nn.AdaptiveMaxPool2d):
                break
            evidence = layer(evidence)
        plans, scores = [], []
        for _ in range(self.depth):
            gate, proposal = self.local(evidence + plan).chunk(2, 1)
            proposal = self.attend(proposal)
            plan = plan + gate.sigmoid() * (proposal.tanh() - plan)
            plans.append(plan)
            keys, values = self.readout(plan.flatten(2).transpose(1, 2)).chunk(2, -1)
            scores.append((keys.softmax(1) * values).sum(1).float())
        scores = torch.stack(scores, 1)
        # A pre-decision baseline must be independent of the sampled halt and move.
        value = scores[:, 0, 5].sigmoid()
        move_log = scores[:, :, :4].log_softmax(-1)
        if self.fixed:
            depth_log = torch.zeros_like(scores[:, :, 4])
            depth_log[:, :-1] = -torch.inf
        else:
            depth_log = halt_log_probs(scores[:, :-1, 4] + self.halt_bias)
        joint = (depth_log[:, :, None] + move_log).flatten(1)
        if replay is None:
            choice = joint.argmax(1) if greedy else torch.multinomial(joint.exp(), 1).squeeze(1)
        else:
            choice = replay
        depth, move = choice // 4, choice % 4
        selected = joint.gather(1, choice[:, None]).squeeze(1)
        entropy = -(joint.exp() * joint.clamp_min(-100)).sum(1)
        # Use gather rather than indexing with a CPU scalar or synchronizing per example.
        seq = torch.stack(plans, 1)
        idx = depth[:, None, None, None, None].expand_as(seq[:, :1])
        carry = seq.gather(1, idx).squeeze(1).contiguous(memory_format=torch.channels_last)
        return carry, move, depth + 1, selected, value, entropy

    def act(self, world, plan, greedy):
        carry, move, depth, logp, value, _ = self.decide(world, plan, greedy)
        return self.grid.step(world, move), carry, move, depth, logp, value

    @torch.no_grad()
    def rollout(self, board, steps, greedy):
        world = self.grid.encode(board)
        plan = torch.zeros_like(world)
        records, starts = [], []
        step = self.act
        if board.is_cuda:
            key = (len(board), greedy, world.dtype)
            if key not in self.graphs:
                self.graphs[key] = CapturedStep(self, world, plan, greedy)
            step = self.graphs[key]
        for t in range(steps):
            if t % CHUNK == 0:
                starts.append((world, plan))
            world, plan, *record = step(world, plan, greedy)
            records.append(record)
        actions, depths, old, values = (torch.stack(x) for x in zip(*records))
        return dict(actions=actions, depths=depths, old=old, values=values,
                    starts=tuple(torch.stack(x) for x in zip(*starts)))


class CapturedStep:
    """One graph per batch shape. Copy outputs because replay reuses their storage."""
    def __init__(self, agent, world, plan, greedy):
        self.w, self.p = world.clone(), plan.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.random.fork_rng(devices=[world.device]), torch.cuda.stream(stream):
            for _ in range(2):
                agent.act(self.w, self.p, greedy)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.out = agent.act(self.w, self.p, greedy)

    def __call__(self, world, plan, greedy):
        self.w.copy_(world)
        self.p.copy_(plan)
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


CHUNK = 8


@torch.no_grad()
def gae(values, wins, live, lam=.95):
    """Undiscounted finite-horizon games. Last valid transition pays win or zero."""
    adv = torch.zeros_like(values)
    future = torch.zeros_like(values[0])
    next_value = wins.float()
    for t in reversed(range(len(values))):
        delta = next_value - values[t]
        future = torch.where(live[t], delta + lam * future, 0.)
        adv[t] = future
        next_value = torch.where(live[t], values[t], wins.float())
    return adv


def replay(agent, board, starts, choices, chunks, envs):
    """Parallel truncated BPTT. Initial chunks also backpropagate through the encoder."""
    world, plan = (s[chunks, envs].contiguous(memory_format=torch.channels_last) for s in starts)
    return replay_batch(agent, board[envs], world, plan, chunks == 0, choices)


def replay_batch(agent, board, world, plan, first, choices):
    world = torch.where(first[:, None, None, None], agent.grid.encode(board), world)
    results = []
    for choice in choices:
        plan, move, _, logp, value, entropy = agent.decide(world, plan, replay=choice)
        results.append((logp, value, entropy))
        world = agent.grid.step(world, move)
    return tuple(torch.stack(x) for x in zip(*results))


def gradients(agent, bf16, board, w, p, first, choices, old, a, target, mask):
    agent.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
        logp, estimate, ent = replay_batch(agent, board, w, p, first, choices)
    ratio = (logp - old).exp()
    gain = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a)
    error = (estimate - target).square()
    loss = ((-gain + .5 * error - .01 * ent) * mask).sum() / mask.sum()
    loss.backward()
    with torch.no_grad():
        return torch.stack([mask.sum(), loss * mask.sum(), (ent * mask).sum(),
                            ((ratio.sub(1).abs() > .2) & mask).sum(), (error * mask).sum()])


class CapturedGradients:
    """Replay forward/backward only. Adam and nonfinite gradient checks stay eager."""
    def __init__(self, agent, bf16, inputs):
        self.buffers = [x.clone() for x in inputs]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                gradients(agent, bf16, *self.buffers)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.stats = gradients(agent, bf16, *self.buffers)
        self.grads = [(p, p.grad) for p in agent.parameters()]

    def __call__(self, inputs):
        for buf, x in zip(self.buffers, inputs):
            buf.copy_(x)
        for param, grad in self.grads:
            param.grad = grad
        self.graph.replay()
        return self.stats.clone()


def update(agent, opt, roll, price, bf16, minibatch=128):
    live, values = roll['live'], roll['values']
    adv = gae(values, roll['wins'], live)
    # Critic estimates wins only. Penalize excess computation separately in the actor.
    target = (adv + values).detach()
    actor = adv - price * (roll['depths'] - 1)
    valid = actor[live]
    actor = (actor - valid.mean()) / valid.std(unbiased=False).clamp_min(1e-5)
    chunks, envs = live[::CHUNK].nonzero(as_tuple=True)
    choice = (roll['depths'] - 1) * 4 + roll['actions']
    stats = []
    for _ in range(2):
        for perm in torch.randperm(len(chunks), device=live.device).split(minibatch):
            count = len(perm)
            if live.is_cuda and count < minibatch:
                perm = F.pad(perm, (0, minibatch-count))
            c, e = chunks[perm], envs[perm]
            t = c[None, :] * CHUNK + torch.arange(CHUNK, device=live.device)[:, None]
            idx = (t.clamp_max(len(live)-1), e[None, :])
            mask = (t < len(live)) & live[idx]
            mask[:, count:] = False
            w, p = (s[c, e].contiguous(memory_format=torch.channels_last) for s in roll['starts'])
            inputs = (roll['board'][e], w, p, c == 0, choice[idx], roll['old'][idx], actor[idx], target[idx], mask)
            if live.is_cuda:
                key = ('grad', minibatch, bf16)
                if key not in agent.graphs:
                    agent.graphs[key] = CapturedGradients(agent, bf16, inputs)
                stats.append(agent.graphs[key](inputs))
            else:
                stats.append(gradients(agent, bf16, *inputs))
            nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    sums = torch.stack(stats).sum(0)
    result = dict(zip(('loss','entropy','clip','value_mse'), (sums[1:] / sums[0]).tolist()))
    brier = (values - roll['wins'].float()).square()[live].mean()
    return dict(**result, brier=brier.item(), value=values[live].mean().item(),
                depth=roll['depths'][live].float().mean().item(), price=price)
