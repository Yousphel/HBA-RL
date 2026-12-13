"""
The eight Step 1 heuristics on the event simulator (two decision points).

ROUTE (a job arrives; only nodes whose full capacity holds the job are allowed):
  First-Fit, Priority-Based, SJF, EDF, Value-Density : first node (index order) with room for the job now,
                                                       else the first allowed node
  Best-Fit      : node with room now that leaves the least free capacity (sum of CPU, GPU, memory shares),
                  else the first allowed node
  Cost-Aware    : cheapest node with room now (cost per hour), else the cheapest allowed node
  Round-Robin   : next allowed node in cyclic order
PICK (a node has room for a queued job; only startable slots are allowed):
  First-Fit, Best-Fit, Cost-Aware, Round-Robin : first startable job in arrival order
  Priority-Based : highest value (the trace has no priority field, so value stands in for priority)
  SJF            : shortest duration
  EDF            : earliest deadline
  Value-Density  : highest value per hour of duration
Ties go to the lower index. Deterministic.
"""
import numpy as np

from env.event_scheduler import ROUTE

NAMES = ['First-Fit', 'Best-Fit', 'Priority-Based', 'Cost-Aware', 'SJF', 'Round-Robin', 'EDF', 'Value-Density']


class Heuristic:
    def __init__(self, name, cost_per_hour):
        assert name in NAMES, name
        self.name = name
        self.cost = np.asarray(cost_per_hour, dtype=float)
        self.rr = 0

    def reset(self):
        self.rr = 0

    # ---------------------------------------------------------------- ROUTE
    def route(self, env, o):
        job, allowed = env.pending_route, np.flatnonzero(o['mask'])
        now = [n for n in allowed if env._fits(job, env.nodes[n].free())]
        if self.name == 'Round-Robin':
            for k in range(env.N):
                n = (self.rr + k) % env.N
                if o['mask'][n]:
                    self.rr = n + 1
                    return int(n)
        if self.name == 'Best-Fit' and now:
            left = [((env.nodes[n].free() - [job.cpu, job.gpu, job.mem]) / np.maximum(env.nodes[n].cap, 1e-9)).sum()
                    for n in now]
            return int(now[int(np.argmin(left))])
        if self.name == 'Cost-Aware':
            pool = now if now else list(allowed)
            return int(pool[int(np.argmin(self.cost[pool]))])
        return int(now[0]) if now else int(allowed[0])

    # ---------------------------------------------------------------- PICK
    def pick(self, env, o):
        slots = np.flatnonzero(o['mask'])
        q = env.nodes[o['node']].queue
        if self.name == 'Priority-Based':
            key = [-q[i].value for i in slots]
        elif self.name == 'SJF':
            key = [q[i].duration for i in slots]
        elif self.name == 'EDF':
            key = [q[i].deadline for i in slots]
        elif self.name == 'Value-Density':
            key = [-q[i].value / max(q[i].duration / 3600.0, 1e-9) for i in slots]
        else:
            return int(slots[0])
        return int(slots[int(np.argmin(key))])

    def act(self, env, o):
        return self.route(env, o) if o['type'] == ROUTE else self.pick(env, o)
