"""
Event-driven cluster scheduler with two decision points.

ROUTE  A job arrives. The agent picks a node. Only nodes whose full
       capacity can hold the job are allowed (mask).
PICK   A node has free capacity and at least one queued job that fits
       now. The agent picks one of the first K queue slots (mask).
       The node keeps starting jobs while one fits (work-conserving).

Time is in real seconds. Rewards come from job completions and are
returned with the next decision (one discount step per decision).

HBA-RL mapping : ROUTE -> macro policy (routing head + subgoal).
                 The subgoal is stored on the chosen node.
                 PICK  -> that node's micro policy, conditioned on the
                 node's stored subgoal.
Flat PPO       : one policy, two heads (route head, pick head), the
                 decision type is the first global feature.
"""
import heapq
from dataclasses import dataclass, field
import numpy as np

ROUTE, PICK = 0, 1
JOB_FEATS = 6          # cpu, gpu, mem (share of node cap), duration, slack, value


@dataclass
class Job:
    jid: int
    arrival: float      # seconds
    duration: float     # seconds
    cpu: float          # cores
    gpu: float          # GPUs
    mem: float          # GB
    value: float
    deadline: float     # absolute seconds
    penalty: float = 0.0    # SLA penalty (late: pro rata, expired: full); used by alibaba_env.ProfitReward
    start: float = -1.0
    finish: float = -1.0
    node: int = -1
    expired: bool = False


@dataclass
class Node:
    cap: np.ndarray                     # [cpu, gpu, mem]
    used: np.ndarray = None
    queue: list = field(default_factory=list)
    subgoal: np.ndarray = None

    def __post_init__(self):
        self.used = np.zeros(3)

    def free(self):
        return self.cap - self.used


def default_reward(job, price_per_gpu_hour=1.0, price_per_core_hour=0.05, late_penalty=0.5):
    """PLACEHOLDER. Port the profit formula of the current environment here
    so the business objective does not change between Step 1 and Step 2."""
    hours = job.duration / 3600.0
    cost = hours * (job.gpu * price_per_gpu_hour + job.cpu * price_per_core_hour)
    gain = job.value if job.finish <= job.deadline else -late_penalty * job.value
    return gain - cost


class EventClusterEnv:
    def __init__(self, node_caps, queue_slots=8, reward_fn=default_reward, subgoal_dim=12, expire_fn=None):
        """expire_fn: None (default) = queued jobs never expire. Otherwise a queued job whose deadline passes
        before it starts leaves the queue and expire_fn(job) is added to the reward (Step 1 rule, FIX5)."""
        self.node_caps = np.asarray(node_caps, dtype=float)      # (N, 3)
        self.N = len(self.node_caps)
        self.K = queue_slots
        self.reward_fn = reward_fn
        self.expire_fn = expire_fn
        self.subgoal_dim = subgoal_dim
        self.ref = np.median(self.node_caps, axis=0)              # for job feature scaling

    # ------------------------------------------------------------ episode
    def reset(self, jobs):
        self.jobs = sorted(jobs, key=lambda j: j.arrival)
        for j in self.jobs:
            j.start = j.finish = -1.0
            j.node = -1
            j.expired = False
        self.nodes = [Node(cap=c.copy()) for c in self.node_caps]
        self.t0 = self.jobs[0].arrival
        self.now = self.t0
        self.events = []                      # (time, seq, kind, payload)
        self.seq = 0
        for j in self.jobs:
            self._push(j.arrival, 'arr', j)
        self.pending_route = None
        self.pick_node = None
        self.acc_reward = 0.0
        self.done_jobs = 0
        self.expired_jobs = 0
        self.arrived = 0
        self.decisions = 0
        return self._advance()

    def _push(self, t, kind, payload):
        heapq.heappush(self.events, (t, self.seq, kind, payload))
        self.seq += 1

    def _fits(self, job, free):
        return job.cpu <= free[0] + 1e-9 and job.gpu <= free[1] + 1e-9 and job.mem <= free[2] + 1e-9

    def _startable(self, n):
        node = self.nodes[n]
        f = node.free()
        return [i for i, j in enumerate(node.queue[: self.K]) if self._fits(j, f)]

    # ------------------------------------------------------------ core loop
    def _advance(self):
        """Process events until a decision is needed or the episode ends."""
        while True:
            if self.pending_route is not None:
                return self._obs(ROUTE)
            for n in range(self.N):                      # work-conserving PICK
                if self._startable(n):
                    self.pick_node = n
                    return self._obs(PICK)
            if not self.events:
                return None                              # episode over
            t, _, kind, x = heapq.heappop(self.events)
            self.now = t
            if kind == 'arr':
                self.arrived += 1
                self.pending_route = x
            elif kind == 'exp':                          # deadline reached while still queued
                job = x
                if job.start < 0 and not job.expired:
                    self.nodes[job.node].queue.remove(job)
                    job.expired = True
                    self.acc_reward += self.expire_fn(job)
                    self.expired_jobs += 1
            else:                                        # completion
                job = x
                node = self.nodes[job.node]
                node.used -= np.array([job.cpu, job.gpu, job.mem])
                node.used = np.maximum(node.used, 0.0)
                self.acc_reward += self.reward_fn(job)
                self.done_jobs += 1

    def step(self, action, subgoal=None):
        """action: node index (ROUTE) or queue slot (PICK).
        subgoal: optional vector stored on the routed node (HBA-RL)."""
        self.decisions += 1
        if self.pending_route is not None:
            job = self.pending_route
            assert self.route_mask()[action], 'ROUTE action outside mask'
            job.node = int(action)
            self.nodes[action].queue.append(job)
            if self.expire_fn is not None:
                self._push(job.deadline, 'exp', job)
            if subgoal is not None:
                self.nodes[action].subgoal = np.asarray(subgoal, dtype=float)
            self.pending_route = None
        else:
            n = self.pick_node
            assert self.pick_mask()[action], 'PICK action outside mask'
            node = self.nodes[n]
            job = node.queue.pop(int(action))
            job.start = self.now
            job.finish = self.now + job.duration
            node.used += np.array([job.cpu, job.gpu, job.mem])
            self._push(job.finish, 'end', job)
            self.pick_node = None
        r, self.acc_reward = self.acc_reward, 0.0
        obs = self._advance()
        done = obs is None
        if done:                                          # rewards after the last decision
            r += self.acc_reward
            self.acc_reward = 0.0
        return obs, r, done, {'now': self.now, 'done_jobs': self.done_jobs}

    # ------------------------------------------------------------ masks
    def route_mask(self):
        j = self.pending_route
        return np.array([self._fits(j, c) for c in self.node_caps])

    def pick_mask(self):
        m = np.zeros(self.K, dtype=bool)
        m[self._startable(self.pick_node)] = True
        return m

    # ------------------------------------------------------------ observations
    def _job_vec(self, j):
        if j is None:
            return np.zeros(JOB_FEATS)
        slack = (j.deadline - self.now) / max(j.duration, 1.0)
        return np.array([j.cpu / self.ref[0], j.gpu / max(self.ref[1], 1), j.mem / self.ref[2],
                         np.log1p(j.duration / 60.0), np.clip(slack, -5, 5), np.log1p(j.value)])

    def global_vec(self, dtype):
        """10 global features. Feature 0 is the decision type."""
        qlen = sum(len(n.queue) for n in self.nodes)
        waits = [self.now - j.arrival for n in self.nodes for j in n.queue]
        running = sum(1 for _, _, k, _ in self.events if k == 'end')
        cap = self.node_caps.sum(0)
        used = sum(n.used for n in self.nodes)
        util = used / np.maximum(cap, 1e-9)
        return np.array([float(dtype), qlen / (self.K * self.N), np.log1p(np.mean(waits) / 60) if waits else 0.0,
                         self.arrived / len(self.jobs), running / max(self.N * 4, 1),
                         util[0], util[1], util[2],
                         self.done_jobs / len(self.jobs), self.decisions / (2 * len(self.jobs))])

    def node_vec(self):
        """4 features per node: cpu, gpu, mem utilisation, queue length / K."""
        out = []
        for n in self.nodes:
            u = n.used / np.maximum(n.cap, 1e-9)
            out += [u[0], u[1], u[2], len(n.queue) / self.K]
        return np.array(out)

    def _obs(self, dtype):
        o = {'type': dtype, 'global': self.global_vec(dtype), 'nodes': self.node_vec()}
        if dtype == ROUTE:
            o['job'] = self._job_vec(self.pending_route)
            o['mask'] = self.route_mask()
        else:
            n = self.pick_node
            q = self.nodes[n].queue[: self.K]
            slots = np.zeros((self.K, JOB_FEATS))
            for i, j in enumerate(q):
                slots[i] = self._job_vec(j)
            o['node'] = n
            o['slots'] = slots.reshape(-1)
            o['subgoal'] = self.nodes[n].subgoal if self.nodes[n].subgoal is not None else np.zeros(self.subgoal_dim)
            o['mask'] = self.pick_mask()
        return o


# ---------------------------------------------------------------- vectors
def route_vector(o):
    """size = 10 + 4N + 6"""
    return np.concatenate([o['global'], o['nodes'], o['job']])


def pick_vector(o, N):
    """size = 10 + 4N + N + 6K  (node one-hot + its queue slots)"""
    onehot = np.zeros(N)
    onehot[o['node']] = 1.0
    return np.concatenate([o['global'], o['nodes'], onehot, o['slots']])


class Credit:
    """Reward credit for two-level agents on one event timeline.

    Each decision earns every environment reward from the moment it is made
    until the next decision with the same key. Keys: 'macro' for the HBA-RL
    macro policy, ('micro', n) for node n, 'flat' for Flat PPO.

        credit = Credit()
        idx = buf.add(state, action, logp, value)   # reward slot starts at 0
        credit.open(key, buf.rewards, idx)
        obs, r, done, _ = env.step(action)
        credit.add(r)
    """
    def __init__(self):
        self.open_slots = {}

    def open(self, key, reward_list, idx):
        self.open_slots[key] = (reward_list, idx)

    def add(self, r):
        for lst, i in self.open_slots.values():
            lst[i] += r
