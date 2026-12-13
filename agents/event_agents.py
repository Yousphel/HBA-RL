"""
Agents for the event simulator (Step 2): HBA-RL, Flat PPO (matched and unmatched), ABL-3 (zero subgoal) and
the random-routing control. Networks, initialisation and PPO settings follow Step 1 (agents/hrl_agent.py):
trunk Linear-LayerNorm-ReLU x2 + Linear-ReLU (h, h, h/2), orthogonal init (gain sqrt 2, heads 0.01),
Adam 3e-4 (eps 1e-5) with cosine decay, gamma 0.99, GAE lambda 0.95, clip 0.1, 4 epochs, KL stop at
1.5 x 0.05, value loss 0.5, gradient clip 0.5, entropy coefficient annealed 0.05 -> 0.001, rewards
normalised by one running mean/std per agent (updated on the macro or flat rewards, as in Step 1).

Decision points (env/event_scheduler.py):
  ROUTE  HBA-RL macro: route head over N nodes (masked) + three strategic heads of 4 (priority, resource,
         SLA). Subgoal = one-hot of the three sampled actions (argmax at evaluation), stored on the node.
  PICK   micro policy of that node: input = pick vector + the node's stored subgoal, head over K slots (masked).
  Flat PPO: one network, input = route and pick features side by side (zeros for the absent part),
         route head over N, pick head over K, decision type = first global feature.
  ABL-3: the subgoal sent with every ROUTE is zeros.  Random routing: uniform over allowed nodes at ROUTE,
         no routing loss; strategic heads and micro policies learn as in HBA-RL.
Credit (env/event_scheduler.Credit): each decision earns every reward until the next decision with the same
key ('macro', ('micro', n), 'flat'). Discount: one step per decision.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.event_scheduler import JOB_FEATS, ROUTE, pick_vector, route_vector

SUBGOAL_DIM = 12
N_GLOBAL = 10


def dims(N, K):
    """Input sizes: route vector, pick vector (without subgoal), flat vector."""
    R = N_GLOBAL + 4 * N + JOB_FEATS
    P = N_GLOBAL + 4 * N + N + JOB_FEATS * K
    Fl = N_GLOBAL + 4 * N + JOB_FEATS + N + JOB_FEATS * K
    return R, P, Fl


def flat_vector(o, N, K):
    g, nodes = o['global'], o['nodes']
    if o['type'] == ROUTE:
        return np.concatenate([g, nodes, o['job'], np.zeros(N), np.zeros(JOB_FEATS * K)])
    onehot = np.zeros(N)
    onehot[o['node']] = 1.0
    return np.concatenate([g, nodes, np.zeros(JOB_FEATS), onehot, o['slots']])


# ---------------------------------------------------------------- parameter counts (no torch needed)
def _mlp3(n_in, h):
    return (n_in * h + h) + 2 * h + (h * h + h) + 2 * h + (h * (h // 2) + h // 2)


def hba_params(N, K=8):
    R, P, _ = dims(N, K)
    macro = _mlp3(R, 256) + 3 * (128 * 4 + 4) + (128 * N + N) + (128 + 1)
    micro = _mlp3(P + SUBGOAL_DIM, 128) + (64 * K + K) + (64 + 1)
    return macro + N * micro


def flat_params(N, h, K=8):
    _, _, Fl = dims(N, K)
    h2 = h // 2
    return _mlp3(Fl, h) + (h2 * N + N) + (h2 * K + K) + (h2 + 1)


def matched_width(N, K=8, lo=64, hi=4096):
    """Flat PPO width whose parameter count is closest to HBA-RL (ties: smaller width)."""
    t = hba_params(N, K)
    return min(range(lo, hi + 1), key=lambda h: (abs(flat_params(N, h, K) - t), h))


# ---------------------------------------------------------------- networks
def trunk(n_in, h):
    return nn.Sequential(nn.Linear(n_in, h), nn.LayerNorm(h), nn.ReLU(),
                         nn.Linear(h, h), nn.LayerNorm(h), nn.ReLU(),
                         nn.Linear(h, h // 2), nn.ReLU())


def init_(module, heads):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
    for hd in heads:
        nn.init.orthogonal_(hd.weight, gain=0.01)


def masked(logits, mask):
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


class MacroNet(nn.Module):
    def __init__(self, n_in, N, h=256):
        super().__init__()
        self.net = trunk(n_in, h)
        self.priority, self.resource, self.sla = (nn.Linear(h // 2, 4) for _ in range(3))
        self.route = nn.Linear(h // 2, N)
        self.value = nn.Linear(h // 2, 1)
        init_(self, [self.priority, self.resource, self.sla, self.route, self.value])

    def forward(self, x):
        f = self.net(x)
        return self.priority(f), self.resource(f), self.sla(f), self.route(f), self.value(f).squeeze(-1)


class MicroNet(nn.Module):
    def __init__(self, n_in, K, h=128):
        super().__init__()
        self.net = trunk(n_in, h)
        self.pick = nn.Linear(h // 2, K)
        self.value = nn.Linear(h // 2, 1)
        init_(self, [self.pick, self.value])

    def forward(self, x):
        f = self.net(x)
        return self.pick(f), self.value(f).squeeze(-1)


class FlatNet(nn.Module):
    def __init__(self, n_in, N, K, h):
        super().__init__()
        self.net = trunk(n_in, h)
        self.route = nn.Linear(h // 2, N)
        self.pick = nn.Linear(h // 2, K)
        self.value = nn.Linear(h // 2, 1)
        init_(self, [self.route, self.pick, self.value])

    def forward(self, x):
        f = self.net(x)
        return self.route(f), self.pick(f), self.value(f).squeeze(-1)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------- buffers and PPO
class RunningMeanStd:
    """Welford reward normalisation (as Step 1)."""
    def __init__(self, eps=1e-4):
        self.mean, self.var, self.count = 0.0, 1.0, eps

    def update(self, x):
        x = np.asarray(x, dtype=float)
        if x.size == 0:
            return
        bm, bv, bc = x.mean(), x.var(), x.size
        d, tot = bm - self.mean, self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    def normalize(self, x):
        return (np.asarray(x, dtype=float) - self.mean) / (math.sqrt(self.var) + 1e-8)


class Buffer:
    """One decision sequence (one key). rewards[i] is filled by Credit until the key's next decision."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.x, self.mask, self.act, self.logp, self.val, self.rewards, self.dones = [], [], [], [], [], [], []

    def __len__(self):
        return len(self.x)

    def add(self, x, mask, act, logp, val):
        self.x.append(np.asarray(x, dtype=np.float32))
        self.mask.append(np.asarray(mask, dtype=bool))
        self.act.append(act)
        self.logp.append(float(logp))
        self.val.append(float(val))
        self.rewards.append(0.0)
        self.dones.append(0.0)
        return len(self.x) - 1

    def end_episode(self):
        if self.dones:
            self.dones[-1] = 1.0


def gae(rewards, values, dones, gamma, lam):
    adv, g = np.zeros(len(rewards)), 0.0
    for i in reversed(range(len(rewards))):
        nv = 0.0 if (i == len(rewards) - 1 or dones[i]) else values[i + 1]
        delta = rewards[i] + gamma * nv - values[i]
        g = delta + gamma * lam * (1.0 - dones[i]) * g
        adv[i] = g
    ret = adv + np.asarray(values)
    if len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return torch.tensor(ret, dtype=torch.float32), torch.tensor(adv, dtype=torch.float32)


class PPOConfig:
    lr = 3e-4
    gamma = 0.99
    lam = 0.95
    clip = 0.1
    epochs = 4
    target_kl = 0.05
    vf_coef = 0.5
    max_grad = 0.5
    ent_max = 0.05
    ent_min = 0.001


def ppo_step(net, opt, loss):
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), PPOConfig.max_grad)
    opt.step()


def clipped(ratio, adv):
    return torch.min(ratio * adv, torch.clamp(ratio, 1 - PPOConfig.clip, 1 + PPOConfig.clip) * adv).mean()


class Base:
    """Shared pieces: optimisers with cosine decay over the number of updates, entropy annealing."""
    def __init__(self, seed, total_updates):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed + 7919)
        self.total_updates = max(int(total_updates), 1)
        self.updates = 0
        self.ent = PPOConfig.ent_max
        self.rms = RunningMeanStd()

    def _opt(self, net):
        opt = torch.optim.Adam(net.parameters(), lr=PPOConfig.lr, eps=1e-5)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.total_updates)
        return opt, sch

    def _anneal(self):
        p = min(self.updates / self.total_updates, 1.0)
        self.ent = PPOConfig.ent_max - (PPOConfig.ent_max - PPOConfig.ent_min) * p


# ---------------------------------------------------------------- HBA-RL (and ABL-3, random routing)
class HBAAgent(Base):
    def __init__(self, N, K=8, seed=0, total_updates=1, zero_subgoal=False, random_routing=False, macro_loss='step1'):
        super().__init__(seed, total_updates)
        assert macro_loss in ('step1', 'joint')
        self.N, self.K = N, K
        self.zero_subgoal, self.random_routing, self.macro_loss = zero_subgoal, random_routing, macro_loss
        R, P, _ = dims(N, K)
        self.macro = MacroNet(R, N)
        self.micro = nn.ModuleList([MicroNet(P + SUBGOAL_DIM, K) for _ in range(N)])
        self.macro_opt = self._opt(self.macro)
        self.micro_opt = [self._opt(m) for m in self.micro]
        self.macro_buf = Buffer()
        self.micro_buf = [Buffer() for _ in range(N)]

    def n_parameters(self):
        return n_params(self.macro) + sum(n_params(m) for m in self.micro)

    # -- acting
    @torch.no_grad()
    def act(self, o, credit=None, deterministic=False):
        """Returns (action, subgoal or None). With credit given, the decision is stored for training."""
        if o['type'] == ROUTE:
            x = route_vector(o)
            mask = torch.as_tensor(o['mask'])
            lp_, lr_, ls_, lroute, v = self.macro(torch.as_tensor(x, dtype=torch.float32))
            dists = [torch.distributions.Categorical(logits=l) for l in (lp_, lr_, ls_)]
            droute = masked(lroute, mask)
            if deterministic:
                strat = [int(d.probs.argmax()) for d in dists]
                node = int(droute.probs.argmax())
            else:
                strat = [int(d.sample()) for d in dists]
                node = int(droute.sample())
            if self.random_routing:
                node = int(self.rng.choice(np.flatnonzero(o['mask'])))
            subgoal = np.zeros(SUBGOAL_DIM, dtype=np.float32)
            if not self.zero_subgoal:
                for k, a in enumerate(strat):
                    subgoal[4 * k + a] = 1.0
            if credit is not None:
                lp_s = sum(float(d.log_prob(torch.tensor(a))) for d, a in zip(dists, strat))
                lp_r = float(droute.log_prob(torch.tensor(node)))
                i = self.macro_buf.add(x, o['mask'], (strat[0], strat[1], strat[2], node), lp_s + lp_r, float(v))
                self.macro_buf.act[i] = (strat[0], strat[1], strat[2], node, lp_s, lp_r)
                credit.open('macro', self.macro_buf.rewards, i)
            return node, subgoal
        n = o['node']
        x = np.concatenate([pick_vector(o, self.N), o['subgoal']])
        logits, v = self.micro[n](torch.as_tensor(x, dtype=torch.float32))
        d = masked(logits, torch.as_tensor(o['mask']))
        a = int(d.probs.argmax()) if deterministic else int(d.sample())
        if credit is not None:
            i = self.micro_buf[n].add(x, o['mask'], a, float(d.log_prob(torch.tensor(a))), float(v))
            credit.open(('micro', n), self.micro_buf[n].rewards, i)
        return a, None

    def end_episode(self):
        self.macro_buf.end_episode()
        for b in self.micro_buf:
            b.end_episode()

    # -- learning
    def update(self):
        self.updates += 1
        self._anneal()
        self.rms.update(self.macro_buf.rewards)
        if len(self.macro_buf):
            self._update_macro()
        for n in range(self.N):
            if len(self.micro_buf[n]):
                self._update_micro(n)
        self.macro_buf.clear()
        for b in self.micro_buf:
            b.clear()

    def _update_macro(self):
        b = self.macro_buf
        x = torch.as_tensor(np.array(b.x))
        mask = torch.as_tensor(np.array(b.mask))
        acts = torch.as_tensor(np.array([a[:4] for a in b.act]), dtype=torch.long)
        old_s = torch.as_tensor([a[4] for a in b.act], dtype=torch.float32)
        old_r = torch.as_tensor([a[5] for a in b.act], dtype=torch.float32)
        ret, adv = gae(self.rms.normalize(b.rewards), b.val, b.dones, PPOConfig.gamma, PPOConfig.lam)
        opt, sch = self.macro_opt
        w_route = 0.0 if self.random_routing else (2.0 if self.macro_loss == 'step1' else 1.0)
        for _ in range(PPOConfig.epochs):
            lp_, lr_, ls_, lroute, v = self.macro(x)
            dists = [torch.distributions.Categorical(logits=l) for l in (lp_, lr_, ls_)]
            droute = masked(lroute, mask)
            new_s = sum(d.log_prob(acts[:, k]) for k, d in enumerate(dists))
            new_r = droute.log_prob(acts[:, 3])
            ent_s = sum(d.entropy() for d in dists).mean()
            ent_r = droute.entropy().mean()
            ratio_s = torch.exp(new_s - old_s)
            ratio_r = torch.exp(new_r - old_r)
            if self.macro_loss == 'step1':
                kl_ratio = ratio_s                     # Step 1: KL check on the strategic heads
                pol = -clipped(ratio_s, adv) - w_route * clipped(ratio_r, adv)
            else:                                      # one joint action
                kl_ratio = ratio_s * ratio_r if w_route else ratio_s
                pol = -clipped(kl_ratio, adv)
            kl = ((kl_ratio - 1) - torch.log(kl_ratio)).mean().item()
            if kl > 1.5 * PPOConfig.target_kl:
                break
            ent = ent_s + (ent_r if w_route else 0.0)
            loss = pol + PPOConfig.vf_coef * F.mse_loss(v, ret) - self.ent * ent
            ppo_step(self.macro, opt, loss)
        sch.step()

    def _update_micro(self, n):
        b, net = self.micro_buf[n], self.micro[n]
        x = torch.as_tensor(np.array(b.x))
        mask = torch.as_tensor(np.array(b.mask))
        acts = torch.as_tensor(b.act, dtype=torch.long)
        old = torch.as_tensor(b.logp, dtype=torch.float32)
        ret, adv = gae(self.rms.normalize(b.rewards), b.val, b.dones, PPOConfig.gamma, PPOConfig.lam)
        opt, sch = self.micro_opt[n]
        for _ in range(PPOConfig.epochs):
            logits, v = net(x)
            d = masked(logits, mask)
            ratio = torch.exp(d.log_prob(acts) - old)
            kl = ((ratio - 1) - torch.log(ratio)).mean().item()
            if kl > 1.5 * PPOConfig.target_kl:
                break
            loss = -clipped(ratio, adv) + PPOConfig.vf_coef * F.mse_loss(v, ret) - self.ent * d.entropy().mean()
            ppo_step(net, opt, loss)
        sch.step()

    def state_dict(self):
        return {'macro': self.macro.state_dict(), 'micro': [m.state_dict() for m in self.micro]}

    def load_state_dict(self, sd):
        self.macro.load_state_dict(sd['macro'])
        for m, s in zip(self.micro, sd['micro']):
            m.load_state_dict(s)


# ---------------------------------------------------------------- Flat PPO
class FlatAgent(Base):
    def __init__(self, N, K=8, seed=0, total_updates=1, hidden=256):
        super().__init__(seed, total_updates)
        self.N, self.K, self.hidden = N, K, hidden
        _, _, Fl = dims(N, K)
        self.net = FlatNet(Fl, N, K, hidden)
        self.opt = self._opt(self.net)
        self.buf = Buffer()

    def n_parameters(self):
        return n_params(self.net)

    @torch.no_grad()
    def act(self, o, credit=None, deterministic=False):
        x = flat_vector(o, self.N, self.K)
        lroute, lpick, v = self.net(torch.as_tensor(x, dtype=torch.float32))
        logits = lroute if o['type'] == ROUTE else lpick
        d = masked(logits, torch.as_tensor(o['mask']))
        a = int(d.probs.argmax()) if deterministic else int(d.sample())
        if credit is not None:
            mask = np.zeros(max(self.N, self.K), dtype=bool)
            mask[:len(o['mask'])] = o['mask']
            i = self.buf.add(x, mask, (int(o['type']), a), float(d.log_prob(torch.tensor(a))), float(v))
            credit.open('flat', self.buf.rewards, i)
        return a, None

    def end_episode(self):
        self.buf.end_episode()

    def update(self):
        self.updates += 1
        self._anneal()
        b = self.buf
        if not len(b):
            return
        self.rms.update(b.rewards)
        x = torch.as_tensor(np.array(b.x))
        mask = torch.as_tensor(np.array(b.mask))
        typ = torch.as_tensor([a[0] for a in b.act], dtype=torch.long)
        acts = torch.as_tensor([a[1] for a in b.act], dtype=torch.long)
        old = torch.as_tensor(b.logp, dtype=torch.float32)
        ret, adv = gae(self.rms.normalize(b.rewards), b.val, b.dones, PPOConfig.gamma, PPOConfig.lam)
        opt, sch = self.opt
        is_route = typ == ROUTE
        for _ in range(PPOConfig.epochs):
            lroute, lpick, v = self.net(x)
            dr = masked(lroute, mask[:, :self.N])
            dp = masked(lpick, mask[:, :self.K])
            a_r = torch.where(is_route, acts, torch.zeros_like(acts)).clamp(max=self.N - 1)
            a_p = torch.where(~is_route, acts, torch.zeros_like(acts)).clamp(max=self.K - 1)
            new = torch.where(is_route, dr.log_prob(a_r), dp.log_prob(a_p))
            ent = torch.where(is_route, dr.entropy(), dp.entropy()).mean()
            ratio = torch.exp(new - old)
            kl = ((ratio - 1) - torch.log(ratio)).mean().item()
            if kl > 1.5 * PPOConfig.target_kl:
                break
            loss = -clipped(ratio, adv) + PPOConfig.vf_coef * F.mse_loss(v, ret) - self.ent * ent
            ppo_step(self.net, opt, loss)
        sch.step()
        b.clear()

    def state_dict(self):
        return {'net': self.net.state_dict()}

    def load_state_dict(self, sd):
        self.net.load_state_dict(sd['net'])


AGENTS = ('hba_rl', 'flat_matched', 'flat_unmatched', 'abl3', 'random_routing')


def make_agent(name, N, K=8, seed=0, total_updates=1, macro_loss='step1'):
    if name == 'hba_rl':
        return HBAAgent(N, K, seed, total_updates, macro_loss=macro_loss)
    if name == 'abl3':
        return HBAAgent(N, K, seed, total_updates, zero_subgoal=True, macro_loss=macro_loss)
    if name == 'random_routing':
        return HBAAgent(N, K, seed, total_updates, random_routing=True, macro_loss=macro_loss)
    if name == 'flat_matched':
        return FlatAgent(N, K, seed, total_updates, hidden=matched_width(N, K))
    if name == 'flat_unmatched':
        return FlatAgent(N, K, seed, total_updates, hidden=256)
    raise ValueError(name)
