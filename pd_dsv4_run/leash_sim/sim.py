#!/usr/bin/env python3
"""Discrete-event simulator for LEASH on Unified KV P/D deployments.

Model (all memory in KV blocks of each node's own pool):
  * Lender P: PP2xTP4 producer on a unified node, lends C4A cold pages to its
    paired D. Free P: standalone TP8 producer, lends nothing; after prefill it
    stashes the request's cold pages into a lender and keeps a local prefix
    cache of what it computed.
  * A P step schedules up to `budget` tokens: running requests first (one chunk
    per request per pipeline slot), then the waiting queue in FCFS order.
    Store hits are admitted asynchronously (prefix blocks held from admission
    until the load returns); a waiting request that holds no blocks and fails
    admission blocks the queue, one that holds blocks is skipped.
  * Per-token block costs: long-range KV `lr` per prompt token held; chunk
    workspace `ws` per in-flight token (released when the chunk completes, or
    when the request is next scheduled under lazy reclamation).
  * Ledger (LEASH, lenders only): local reservations (full prompt from
    admission until the source blocks are reusable, plus in-flight workspace)
    must fit U_cap = C - lend_budget - slack; lent pages (committed at decode
    admission, released after restore) must fit lend_budget. Without a ledger
    lent pages and local work share the physical pool.
  * D: decode slots limited by resident KV; per-token ITL grows with batch.

Routing policies: rr, lw (least expected wait), lwg (lw that only considers a
lender whose ledger fits the request now), ft (fixed intensity threshold), ftg
(ft with the same routing-time ledger check; the LEASH policy), at (adaptive
threshold: log(theta) falls by eta times the expected-wait gap between the
least-loaded lender and free P on every decision), atg (at with the
routing-time ledger check). With a ledger, a request a lender cannot admit is
redirected to the free P with the least expected wait.
"""

import heapq
import itertools
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass

import workload


@dataclass
class Config:
    lenders: int = 1
    frees: int = 0
    lanes: int = 64
    seed: int = 42
    warmup_s: float = 1800.0
    measure_s: float = 3600.0
    grace_s: float = 900.0
    policy: str = 'lw'
    theta: float = 5.0
    eta: float = 0.02
    # 'sta': online size threshold. The router keeps the tails of the last
    # sta_window arrivals and routes a tail above the work quantile that puts
    # the lenders' capacity share (from the nodes' speeds) above it; until
    # sta_min samples it routes by least wait.
    sta_window: int = 300
    sta_min: int = 50
    ledger: bool = False
    lend_frac: float = 0.5
    slack_frac: float = 0.02
    ws_slice_max: float = 0.5
    reclaim: str = 'eager'
    budget: int = 8192
    max_seqs: int = 128
    pool_blocks: float = 80239.0
    lr_per_tok: float = 5 / 256
    ws_per_tok: float = 14876 / 8192
    lend_per_100k: float = 0.018
    free_lr_factor: float = 2.0
    free_speed: float = 1.0
    lender_speed: float = 1.0
    rtt_base: float = 3.1
    rtt_per_tok: float = 0.25e-3
    rtt_per_tok_ctx: float = 1.1e-9
    admit_ws_blocks: float = 8800.0
    inflight_reserve: bool = True
    pp_mode: str = 'none'
    # Pipelined step spacing when it is not rtt / depth (the slowest stage plus
    # the main-thread gap); 0 keeps rtt / depth.
    period_base: float = 0.0
    period_per_tok: float = 0.0
    # Pipeline depth of a free P (2 = PP2 on one host).
    free_depth: int = 1
    tail_scale: float = 1.0
    load_ctrl_s: float = 8.4
    load_s_per_100k: float = 0.32
    # Async loads admitted past a spent step budget, up to this many steps of
    # known work (UNIFIED_KV_LOAD_LOOKAHEAD_STEPS), keeping this many blocks
    # free (UNIFIED_KV_LOAD_LOOKAHEAD_MIN_FREE_BLOCKS); 0 = off.
    load_lookahead_steps: int = 0
    load_lookahead_min_free_blocks: float = 4096.0
    handoff_s: float = 15.0
    # Seconds after decode admission until the P frees the request's non-lent
    # blocks (warm release); 0 = at handoff_s, together with the first token.
    warm_release_s: float = 0.0
    stash_gbps: float = 10.0
    restore_s: float = 25.0
    d_res_per_100k: float = 0.030
    # Per-request resident ratio r (share of C4A pages kept on D). d_res and
    # lend above hold at r = res_ref; other r scale them with C4A being
    # c4a_share of the KV bytes and the rest held whole on D. residency:
    # 'static' uses r_static (None = the reference split); 'balance' picks r
    # from r_options at decode admission to even out D's and the lender's
    # fill (the two HBM pools of a unified node as one).
    residency: str = 'static'
    r_static: float = None
    res_ref: float = 0.4
    c4a_share: float = 0.79
    r_options: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
    itl0_ms: float = 51.4
    itl1_ms: float = 1.1
    d_max_seqs: int = 128
    tail_noise: float = 0.0
    redirect_delay_s: float = 0.0
    # The previous turn's output is a cache hit when the prefix covers the
    # previous prompt (a deployment that keeps the generated KV; the AgentX
    # replay prompts carry the trace's outputs, not the model's).
    gen_reuse: bool = False
    cache_bust: bool = True
    sample_s: float = 2.0


@dataclass(eq=False)
class Req:
    rid: int
    lane: object
    stream: tuple
    kind: str
    prompt: int
    reuse: int
    out: int
    issue_t: float
    est_tail: int = 0
    p: object = None
    d: object = None
    state: str = 'queued'
    local_hit: int = 0
    load_tok: int = 0
    held: float = 0.0
    reserved: float = 0.0
    sched_tok: int = 0
    done_tok: int = 0
    inflight: int = 0
    ws_last: float = 0.0
    redirected: bool = False
    t_redirect: float = None
    lend_blocks: float = 0.0
    lend_node: object = None
    d_res: float = 0.0
    itl_ms: float = 0.0
    t_admit: float = None
    t_first: float = None
    t_pdone: float = None
    t_dadmit: float = None
    t_ftok: float = None
    t_done: float = None
    p_released: bool = False

    @property
    def tail(self):
        return max(1, self.prompt - self.reuse)

    @property
    def rho(self):
        return self.reuse / max(1, self.est_tail)


class Sim:
    def __init__(self, cfg, traces):
        self.cfg = cfg
        self.now = 0.0
        self.events = []
        self.seq = itertools.count()
        self.rid = itertools.count()
        self.rng = random.Random(cfg.seed)
        self.sampler = workload.TraceSampler(traces, cfg.seed)
        self.lenders = [PNode(self, f'L{i}', 'lender') for i in range(cfg.lenders)]
        self.frees = [PNode(self, f'F{i}', 'free') for i in range(cfg.frees)]
        self.ds = [DNode(self, f'D{i}', lender) for i, lender in enumerate(self.lenders)]
        for lender, d in zip(self.lenders, self.ds):
            lender.d = d
        self.router = Router(self)
        self.done = []
        self.samples = []
        self.redirects = 0
        self.violations = {'physical': 0, 'ledger': 0, 'uncovered': 0}
        self.end_t = cfg.warmup_s + cfg.measure_s

    def at(self, t, fn, *args):
        heapq.heappush(self.events, (t, next(self.seq), fn, args))

    def run(self):
        for i in range(self.cfg.lanes):
            Lane(self, i).start()
        self.at(0.0, self.sample)
        horizon = self.end_t + self.cfg.grace_s
        while self.events:
            t, _, fn, args = heapq.heappop(self.events)
            if t > horizon:
                break
            self.now = t
            fn(*args)
        return self

    def sample(self):
        for node in self.lenders + self.frees:
            if node.used + node.ws_used + node.lent > node.C + 1e-6:
                self.violations['physical'] += 1
            if node.ledger and (node.R > node.u_cap + 1e-6 or node.L > node.lend_budget + 1e-6):
                self.violations['ledger'] += 1
            if node.ledger and (node.used > node.R + 1e-6 or node.ws_used > node.ws * node.budget * node.depth + 1e-6):
                self.violations['uncovered'] += 1
        if self.now >= self.cfg.warmup_s and self.now < self.end_t:
            row = {'t': self.now}
            for node in self.lenders + self.frees:
                row[node.name] = node.snapshot()
            for d in self.ds:
                row[d.name] = {'active': len(d.decoding), 'queue': len(d.queue), 'res': d.res_used}
            self.samples.append(row)
        if self.now < self.end_t:
            self.at(self.now + self.cfg.sample_s, self.sample)

    def issue(self, lane, stream, kind, row, prev=None):
        prompt, out, reuse, _ = row
        if self.cfg.gen_reuse and prev is not None and reuse >= prev[0] - 64:
            reuse = min(prompt - 1, reuse + prev[1])
        if self.cfg.cache_bust and kind == 'sub' and stream[3] == 0:
            reuse = 0
        if self.cfg.tail_scale != 1.0:
            reuse = max(0, prompt - min(prompt, round(max(1, prompt - reuse) * self.cfg.tail_scale)))
        r = Req(next(self.rid), lane, stream, kind, prompt, reuse, out, self.now)
        noise = self.cfg.tail_noise
        r.est_tail = max(1, int(r.tail * (math.exp(self.rng.gauss(0, noise)) if noise else 1.0)))
        self.router.route(r).enqueue(r)
        return r

    def finish(self, r):
        r.t_done = self.now
        self.done.append(r)
        r.lane.on_done(r)


class PNode:
    def __init__(self, sim, name, kind):
        cfg = sim.cfg
        self.sim, self.name, self.kind = sim, name, kind
        self.C = cfg.pool_blocks
        self.lr = cfg.lr_per_tok * (cfg.free_lr_factor if kind == 'free' else 1.0)
        self.ws = cfg.ws_per_tok
        self.admit_ws = cfg.admit_ws_blocks / cfg.budget
        self.depth = 1
        if kind == 'lender' and cfg.pp_mode in ('v1', 'v2'):
            self.depth = 2
            self.ws = cfg.ws_per_tok / 2
        elif kind == 'free' and cfg.free_depth > 1:
            self.depth = cfg.free_depth
            self.ws = cfg.ws_per_tok / cfg.free_depth
        self.speed = cfg.free_speed if kind == 'free' else cfg.lender_speed
        self.ledger = cfg.ledger and kind == 'lender'
        self.lend_budget = cfg.lend_frac * self.C if self.ledger else math.inf
        self.budget = cfg.budget
        self.u_cap = math.inf
        if self.ledger:
            local = self.C - self.lend_budget - cfg.slack_frac * self.C
            ws_slice = min(self.ws * cfg.budget * self.depth, cfg.ws_slice_max * local)
            self.budget = max(256, int(ws_slice / (self.ws * self.depth)))
            self.u_cap = local - self.ws * self.budget * self.depth
        self.waiting = []
        self.running = []
        self.used = 0.0
        self.ws_used = 0.0
        self.lent = 0.0
        self.cache = OrderedDict()
        self.cache_blocks = 0.0
        self.R = 0.0
        self.L = 0.0
        self.inflight_steps = 0
        self.next_start = 0.0
        self.wake_pending = False
        self.busy_until = 0.0
        self.busy = 0.0
        self.work_tok = 0
        self.d = None

    def clean(self):
        return self.C - self.used - self.ws_used - self.lent - self.cache_blocks

    def evictable_ok(self, need, keep=None):
        spare = self.cache_blocks - (self.cache[keep][1] if keep in self.cache else 0.0)
        return self.clean() + spare >= need - 1e-9

    def take(self, need, keep=None):
        while self.clean() < need - 1e-9 and self.cache:
            key = next(iter(self.cache))
            if key == keep and len(self.cache) == 1:
                break
            if key == keep:
                self.cache.move_to_end(key)
                key = next(iter(self.cache))
            _, blocks = self.cache.pop(key)
            self.cache_blocks -= blocks
        return self.clean() >= need - 1e-9

    def tput(self):
        cfg = self.sim.cfg
        return self.budget * self.speed * self.depth / (cfg.rtt_base + cfg.rtt_per_tok * self.budget)

    def backlog_tok(self):
        return sum(r.tail - r.sched_tok for r in self.running) + sum(r.tail - r.sched_tok for r in self.waiting)

    def est_wait(self, r):
        wait = (self.backlog_tok() + r.est_tail) / self.tput()
        if r.reuse and r.stream not in self.cache:
            wait += self.sim.cfg.load_ctrl_s
        return wait

    def admissible(self, r):
        if not self.ledger:
            return True
        pending = sum(self.lr * (q.reuse + q.tail) for q in self.waiting if q.state == 'queued')
        return self.R + pending + self.lr * (r.reuse + r.tail) <= self.u_cap + 1e-9

    def enqueue(self, r):
        r.p = self
        r.state = 'queued'
        self.waiting.append(r)
        self.kick()

    def kick(self):
        if not self.wake_pending:
            self.wake_pending = True
            self.sim.at(max(self.sim.now, self.next_start), self.try_step)

    def admit(self, r, extra=0.0):
        entry = self.cache.get(r.stream)
        hit = min(entry[0], r.reuse) if entry else 0
        need_full = self.lr * (r.prompt - hit) + self.admit_ws * min(r.tail, self.budget) + extra
        if r.reuse - hit > 0 and self.sim.cfg.inflight_reserve:
            need_full += self.inflight_reserved()
        if self.ledger and self.R + self.lr * (r.reuse + r.tail) > self.u_cap + 1e-9:
            return False
        if not self.evictable_ok(need_full, keep=r.stream):
            return False
        if entry:
            self.cache.pop(r.stream)
            self.cache_blocks -= entry[1]
            self.used += self.lr * hit
        r.local_hit = hit
        r.load_tok = r.reuse - hit
        hold = self.lr * (hit + r.load_tok)
        if not self.take(hold - self.lr * hit):
            return False
        self.used += hold - self.lr * hit
        r.held = hold
        if self.ledger:
            r.reserved = self.lr * (r.reuse + r.tail)
            self.R += r.reserved
        r.t_admit = self.sim.now
        return True

    def inflight_reserved(self):
        budget = self.budget
        total = 0.0
        for r in itertools.chain(self.running, self.waiting):
            if r.state in ('loading', 'ready', 'running') and r.sched_tok < r.tail:
                rem = r.tail - r.sched_tok
                total += self.lr * rem + self.admit_ws * min(rem, budget)
        return total

    def chunk_ok(self, r, n):
        need = (self.lr + self.ws) * n
        if self.sim.cfg.reclaim == 'lazy':
            need -= r.ws_last
        return self.take(need)

    def start_chunk(self, r, n):
        if self.sim.cfg.reclaim == 'lazy' and r.ws_last:
            self.ws_used -= r.ws_last
            r.ws_last = 0.0
        self.used += self.lr * n
        r.held += self.lr * n
        self.ws_used += self.ws * n
        r.sched_tok += n
        r.inflight += 1
        if r.t_first is None:
            r.t_first = self.sim.now

    def redirect(self, r):
        target = self.sim.router.best_free(r)
        if target is None:
            return False
        self.waiting.remove(r)
        r.redirected = True
        r.t_redirect = self.sim.now
        self.sim.redirects += 1
        if self.sim.cfg.redirect_delay_s > 0:
            r.state = 'redirecting'
            self.sim.at(self.sim.now + self.sim.cfg.redirect_delay_s, target.enqueue, r)
        else:
            target.enqueue(r)
        return True

    def try_step(self):
        self.wake_pending = False
        sim, cfg = self.sim, self.sim.cfg
        if self.inflight_steps >= self.depth or sim.now < self.next_start - 1e-9:
            return
        budget = self.budget
        batch = []
        for r in self.running:
            if budget <= 0:
                break
            remaining = r.tail - r.sched_tok
            if remaining <= 0 or r.inflight >= self.depth:
                continue
            n = min(remaining, budget)
            if not self.chunk_ok(r, n):
                break
            self.start_chunk(r, n)
            batch.append((r, n))
            budget -= n
        i = 0
        while budget > 0 and i < len(self.waiting) and len(self.running) < cfg.max_seqs:
            r = self.waiting[i]
            if r.state == 'loading':
                i += 1
                continue
            if r.state == 'queued':
                if not self.admit(r):
                    if self.ledger and self.redirect(r):
                        continue
                    break
                if r.load_tok > 0:
                    r.state = 'loading'
                    sim.at(sim.now + cfg.load_ctrl_s + cfg.load_s_per_100k * r.load_tok / 1e5, self.loaded, r)
                    i += 1
                    continue
                r.state = 'ready'
            n = min(r.tail - r.sched_tok, budget)
            if not self.chunk_ok(r, n):
                if r.held > 0:
                    i += 1
                    continue
                break
            self.waiting.pop(i)
            self.running.append(r)
            r.state = 'running'
            self.start_chunk(r, n)
            batch.append((r, n))
            budget -= n
        if budget <= 0 and cfg.load_lookahead_steps > 0:
            self.lookahead_loads()
        if not batch:
            return
        tok = sum(n for _, n in batch)
        ctx = sum(n * (r.reuse + r.sched_tok) for r, n in batch)
        rtt = (cfg.rtt_base + cfg.rtt_per_tok * tok + cfg.rtt_per_tok_ctx * ctx) / self.speed
        period = rtt / self.depth
        if cfg.period_per_tok > 0 and self.depth > 1:
            period = (cfg.period_base + cfg.period_per_tok * tok
                      + cfg.rtt_per_tok_ctx * ctx / self.depth) / self.speed
        if cfg.pp_mode == 'v1' and self.depth > 1 and any(r.sched_tok >= r.tail for r, _ in batch):
            period = rtt
        self.next_start = sim.now + period
        self.inflight_steps += 1
        start = max(sim.now, self.busy_until)
        self.busy_until = sim.now + period
        if sim.now >= cfg.warmup_s and sim.now < sim.end_t:
            self.busy += self.busy_until - start
            self.work_tok += tok
        sim.at(sim.now + rtt, self.step_done, batch)
        self.kick()

    def lookahead_loads(self):
        """Admit async loads once the step budget is spent, as the real scheduler."""
        cfg = self.sim.cfg
        known = sum(r.tail - r.sched_tok for r in self.running)
        known += sum(r.tail - r.sched_tok for r in self.waiting if r.state in ('loading', 'ready'))
        left = cfg.load_lookahead_steps * self.budget - known
        for r in list(self.waiting):
            if left <= 0:
                break
            if r.state != 'queued':
                continue
            entry = self.cache.get(r.stream)
            if r.reuse - (min(entry[0], r.reuse) if entry else 0) <= 0:
                break
            if not self.admit(r, extra=cfg.load_lookahead_min_free_blocks):
                break
            r.state = 'loading'
            self.sim.at(self.sim.now + cfg.load_ctrl_s + cfg.load_s_per_100k * r.load_tok / 1e5,
                        self.loaded, r)
            left -= max(r.tail, 1)

    def loaded(self, r):
        r.state = 'ready'
        self.kick()

    def step_done(self, batch):
        self.inflight_steps -= 1
        for r, n in batch:
            r.done_tok += n
            r.inflight -= 1
            ws = self.ws * n
            if self.sim.cfg.reclaim == 'lazy':
                r.ws_last += ws
            else:
                self.ws_used -= ws
            if r.done_tok >= r.tail:
                self.running.remove(r)
                if r.ws_last:
                    self.ws_used -= r.ws_last
                    r.ws_last = 0.0
                r.state = 'handoff'
                r.t_pdone = self.sim.now
                self.sim.router.pick_d(r).enqueue(r)
        self.kick()

    def release(self, r):
        self.used -= r.held
        if self.ledger:
            self.R -= r.reserved
            r.reserved = 0.0
        if self.kind == 'free':
            self.cache[r.stream] = (r.prompt, r.held)
            self.cache.move_to_end(r.stream)
            self.cache_blocks += r.held
        r.held = 0.0
        self.kick()

    def lend_ok(self, blocks, local_source):
        if self.ledger:
            return self.L + blocks <= self.lend_budget + 1e-9
        if local_source:
            return True
        return self.take(blocks)

    def lend(self, blocks, local_source):
        self.L += blocks
        if local_source:
            return
        self.take(blocks)
        self.lent += blocks

    def convert_local(self, r):
        self.used -= r.lend_blocks
        r.held -= r.lend_blocks
        self.lent += r.lend_blocks

    def unlend(self, blocks):
        self.L -= blocks
        self.lent -= blocks
        self.kick()

    def state(self):
        """Why the P is (not) computing right now, for diagnostics only."""
        if self.inflight_steps > 0:
            return 'busy'
        lazy = self.sim.cfg.reclaim == 'lazy'
        has_work = False
        for r in self.running:
            rem = r.tail - r.sched_tok
            if rem > 0 and r.inflight < self.depth:
                has_work = True
                n = min(rem, self.budget)
                if not self.evictable_ok((self.lr + self.ws) * n - (r.ws_last if lazy else 0.0)):
                    return 'chunk_mem'
        for r in self.waiting:
            if r.state == 'loading':
                continue
            has_work = True
            if r.state == 'ready':
                n = min(r.tail - r.sched_tok, self.budget)
                if not self.evictable_ok((self.lr + self.ws) * n):
                    if r.held > 0:
                        continue
                    return 'chunk_mem'
                return 'other'
            entry = self.cache.get(r.stream)
            hit = min(entry[0], r.reuse) if entry else 0
            if self.ledger and self.R + self.lr * (r.reuse + r.tail) > self.u_cap + 1e-9:
                return 'ledger'
            need = self.lr * (r.prompt - hit) + self.admit_ws * min(r.tail, self.budget)
            if not self.evictable_ok(need, keep=r.stream):
                return 'admit_mem'
            if r.reuse - hit > 0 and self.sim.cfg.inflight_reserve and \
                    not self.evictable_ok(need + self.inflight_reserved(), keep=r.stream):
                return 'admit_reserve'
            return 'other'
        if has_work:
            return 'chunk_mem'
        return 'loading' if any(r.state == 'loading' for r in self.waiting) else 'empty'

    def snapshot(self):
        stage = sum(r.held for r in self.waiting)
        run = sum(r.held for r in self.running)
        return {'run_lr': run, 'ws': self.ws_used, 'staged': stage,
                'handoff': self.used - run - stage, 'lent': self.lent, 'cache': self.cache_blocks,
                'n_run': len(self.running), 'n_wait': len(self.waiting),
                'n_load': sum(r.state == 'loading' for r in self.waiting), 'R': self.R, 'L': self.L,
                'state': self.state()}


class DNode:
    def __init__(self, sim, name, lender):
        self.sim, self.name, self.lender = sim, name, lender
        self.queue = deque()
        self.active = set()
        self.decoding = set()
        self.res_used = 0.0

    def enqueue(self, r):
        r.d = self
        self.queue.append(r)
        self.try_admit()

    def split(self, ctx, ratio):
        """(share of D, lender blocks) of a request kept at resident ratio."""
        cfg = self.sim.cfg
        d_scale = (ratio * cfg.c4a_share + 1 - cfg.c4a_share) / (cfg.res_ref * cfg.c4a_share + 1 - cfg.c4a_share)
        l_scale = (1 - ratio) / (1 - cfg.res_ref)
        return (cfg.d_res_per_100k * d_scale * ctx / 1e5,
                cfg.lend_per_100k * l_scale * ctx / 1e5 * cfg.pool_blocks)

    def choose(self, r, local):
        cfg = self.sim.cfg
        node = self.lender
        if cfg.residency != 'balance':
            res, lend = self.split(r.prompt, cfg.r_static if cfg.r_static is not None else cfg.res_ref)
            if self.res_used + res > 1.0 or not node.lend_ok(lend, local):
                return None
            return res, lend
        best = None
        base = node.used + node.ws_used + node.lent
        for ratio in sorted(cfg.r_options, reverse=True):
            res, lend = self.split(r.prompt, ratio)
            if self.res_used + res > 1.0:
                continue
            if not local and not node.evictable_ok(lend):
                continue
            p_after = (base - (r.held - lend) if local else base + lend) / node.C
            score = max(self.res_used + res, p_after)
            if best is None or score < best[0] - 1e-9:
                best = (score, res, lend)
        if best is None or (not local and not node.lend_ok(best[2], local)):
            return None
        return best[1], best[2]

    def try_admit(self):
        cfg = self.sim.cfg
        while self.queue:
            r = self.queue[0]
            local = r.p is self.lender
            if len(self.active) >= cfg.d_max_seqs:
                return
            picked = self.choose(r, local)
            if picked is None:
                return
            res, lend = picked
            self.queue.popleft()
            self.res_used += res
            r.d_res = res
            r.lend_blocks = lend
            r.lend_node = self.lender
            self.lender.lend(lend, local)
            r.t_dadmit = self.sim.now
            self.active.add(r)
            delay = cfg.handoff_s
            if not local:
                delay = max(delay, lend * 299520 * 8 / (cfg.stash_gbps * 1e9))
            self.sim.at(self.sim.now + delay, self.pulled, r)
            self.sim.at(self.sim.now + max(delay, cfg.warm_release_s), self.release_p, r)

    def release_p(self, r):
        if r.p_released:
            return
        r.p_released = True
        if r.p is self.lender:
            self.lender.convert_local(r)
        r.p.release(r)

    def pulled(self, r):
        cfg = self.sim.cfg
        if not cfg.warm_release_s:
            self.release_p(r)
        self.decoding.add(r)
        r.itl_ms = cfg.itl0_ms + cfg.itl1_ms * len(self.decoding)
        r.t_ftok = self.sim.now + r.itl_ms / 1000
        self.sim.at(self.sim.now + r.out * r.itl_ms / 1000, self.decoded, r)

    def decoded(self, r):
        self.release_p(r)
        self.active.discard(r)
        self.decoding.discard(r)
        self.res_used -= r.d_res
        self.sim.at(self.sim.now + self.sim.cfg.restore_s, r.lend_node.unlend, r.lend_blocks)
        self.sim.finish(r)
        self.try_admit()


class Router:
    def __init__(self, sim):
        self.sim = sim
        self.rr = itertools.cycle(sim.lenders + sim.frees)
        self.log_theta = math.log(sim.cfg.theta)
        self.lender_tok = 0
        self.total_tok = 0
        self.recent_tails = deque(maxlen=sim.cfg.sta_window)
        self.sta_thresholds = []

    def best(self, nodes, r):
        return min(nodes, key=lambda n: n.est_wait(r)) if nodes else None

    def best_free(self, r):
        return self.best(self.sim.frees, r)

    def route(self, r):
        sim, cfg = self.sim, self.sim.cfg
        lenders, frees = sim.lenders, sim.frees
        if not frees:
            target = self.best(lenders, r)
        elif cfg.policy == 'rr':
            target = next(self.rr)
        elif cfg.policy == 'lw':
            target = self.best(lenders + frees, r)
        elif cfg.policy == 'lwg':
            target = self.best([n for n in lenders if n.admissible(r)] + frees, r)
        elif cfg.policy == 'st':
            # Size interval routing: tails above theta tokens to the lenders.
            target = self.best(lenders if r.est_tail > cfg.theta else frees, r)
        elif cfg.policy == 'sta':
            self.recent_tails.append(r.est_tail)
            if len(self.recent_tails) < cfg.sta_min:
                target = self.best(lenders + frees, r)
            else:
                cap_l = sum(n.tput() for n in lenders)
                share = cap_l / (cap_l + sum(n.tput() for n in frees))
                tails = sorted(self.recent_tails, reverse=True)
                goal, acc, thr = share * sum(tails), 0, tails[-1]
                for t in tails:
                    acc += t
                    if acc >= goal:
                        thr = t
                        break
                if sim.now >= cfg.warmup_s:
                    self.sta_thresholds.append(thr)
                target = self.best(lenders if r.est_tail > thr else frees, r)
        elif cfg.policy == 'stf':
            # Reverse size interval routing: tails above theta to the free Ps.
            target = self.best(frees if r.est_tail > cfg.theta else lenders, r)
        elif cfg.policy == 'lwf':
            # Least expected wait; a lender is eligible only for rho <= theta.
            target = self.best([n for n in lenders if r.rho <= cfg.theta and n.admissible(r)] + frees, r)
        else:
            if cfg.policy in ('at', 'atg'):
                wl = min(n.est_wait(r) for n in lenders)
                wf = min(n.est_wait(r) for n in frees)
                self.log_theta -= cfg.eta * (wl - wf)
                self.log_theta = min(max(self.log_theta, math.log(1e-3)), math.log(1e4))
            theta = math.exp(self.log_theta)
            if r.rho > theta:
                target = self.best(frees, r)
            elif cfg.policy in ('ftg', 'atg'):
                target = self.best([n for n in lenders if n.admissible(r)] or frees, r)
            else:
                target = self.best(lenders, r)
        if sim.now >= cfg.warmup_s:
            self.total_tok += r.tail
            if target.kind == 'lender':
                self.lender_tok += r.tail
        return target

    def pick_d(self, r):
        if r.p.kind == 'lender':
            return r.p.d
        return max(self.sim.ds, key=lambda d: (d.lender.lend_budget - d.lender.L
                                               if d.lender.ledger else -d.lender.lent) - 1e3 * len(d.queue))


class Lane:
    def __init__(self, sim, idx):
        self.sim, self.idx = sim, idx
        self.instance = itertools.count()

    def start(self):
        trace, j0, delay = self.sim.sampler.first()
        self.begin(trace, j0, delay)

    def begin(self, trace, j0, delay):
        self.trace = trace
        self.inst = (self.idx, next(self.instance))
        self.main_next = j0
        self.main_busy = False
        self.subs_open = 0
        self.join_wait = {}
        self.main_ready_t = self.sim.now + delay
        if j0 == 0:
            for k, sa in enumerate(trace['subs']):
                if sa['after'] == -1:
                    self.spawn(k, sa)
        self.sim.at(self.main_ready_t, self.try_main)

    def try_main(self):
        trace = self.trace
        j = self.main_next
        if j >= len(trace['main']):
            if self.subs_open == 0 and not self.main_busy:
                self.begin(*self.sim.sampler.recycle())
            return
        if self.main_busy or self.join_wait.get(j, 0) > 0 or self.sim.now < self.main_ready_t - 1e-9:
            return
        self.main_busy = True
        self.sim.issue(self, (self.inst, 'main'), 'main', trace['main'][j],
                       trace['main'][j - 1] if j else None)

    def on_done(self, r):
        if r.stream[1] == 'main':
            j = self.main_next
            self.main_busy = False
            self.main_next += 1
            for k, sa in enumerate(self.trace['subs']):
                if sa['after'] == j:
                    self.spawn(k, sa)
            nxt = self.main_next
            delay = self.trace['main'][nxt][3] if nxt < len(self.trace['main']) else 0.0
            self.main_ready_t = self.sim.now + delay
            self.sim.at(self.main_ready_t, self.try_main)
        else:
            k, idx = r.stream[2], r.stream[3]
            sa = self.trace['subs'][k]
            if idx + 1 < len(sa['reqs']):
                row = sa['reqs'][idx + 1]
                self.sim.at(self.sim.now + row[3], self.issue_sub, k, idx + 1)
            else:
                self.subs_open -= 1
                if sa['join'] is not None:
                    self.join_wait[sa['join']] -= 1
                self.sim.at(self.sim.now, self.try_main)

    def spawn(self, k, sa):
        self.subs_open += 1
        if sa['join'] is not None:
            self.join_wait[sa['join']] = self.join_wait.get(sa['join'], 0) + 1
        self.sim.at(self.sim.now + sa['delay'], self.issue_sub, k, 0)

    def issue_sub(self, k, idx):
        reqs = self.trace['subs'][k]['reqs']
        self.sim.issue(self, (self.inst, 'sub', k, idx), 'sub', reqs[idx], reqs[idx - 1] if idx else None)


def _mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float('nan')


def pct(values, p):
    if not values:
        return float('nan')
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def summarize(sim):
    cfg = sim.cfg
    win = [r for r in sim.done if cfg.warmup_s <= r.issue_t < sim.end_t]
    ttft = [r.t_ftok - r.issue_t for r in win]
    itl = [r.itl_ms for r in win]
    out = {'policy': cfg.policy, 'lanes': cfg.lanes, 'lend_frac': cfg.lend_frac if cfg.ledger else None,
           'completed': len(win), 'req_s': len(win) / cfg.measure_s,
           'prompt_mean': sum(r.prompt for r in win) / max(1, len(win)),
           'out_mean': sum(r.out for r in win) / max(1, len(win)),
           'computed_share': sum(r.tail for r in win) / max(1, sum(r.prompt for r in win)),
           'out_tok_s': sum(r.out for r in win) / cfg.measure_s,
           'ttft_mean': sum(ttft) / len(ttft) if ttft else float('nan'),
           'ttft_p50': pct(ttft, .5), 'ttft_p90': pct(ttft, .9), 'ttft_p99': pct(ttft, .99),
           'itl_mean': sum(itl) / len(itl) if itl else float('nan'), 'itl_p90': pct(itl, .9),
           'seg_queue': _mean(r.t_admit - r.issue_t for r in win if r.t_admit is not None),
           'seg_load_wait': _mean(r.t_first - r.t_admit for r in win if r.reuse and r.t_first is not None),
           'seg_compute': _mean(r.t_pdone - r.t_first for r in win if r.t_pdone is not None),
           'seg_d_wait': _mean(r.t_dadmit - r.t_pdone for r in win if r.t_dadmit is not None),
           'seg_handoff': _mean(r.t_ftok - r.t_dadmit for r in win if r.t_ftok is not None),
           'redirects': sim.redirects,
           'violations': dict(sim.violations),
           'lender_tok_share': sim.router.lender_tok / max(1, sim.router.total_tok),
           'theta_final': math.exp(sim.router.log_theta)}
    n = max(1, len(sim.samples))
    for node in sim.lenders + sim.frees:
        rows = [s[node.name] for s in sim.samples]
        C = node.C
        own = [100 * (x['run_lr'] + x['ws'] + x['staged'] + x['handoff']) / C for x in rows]
        out[node.name] = {
            'busy': node.busy / cfg.measure_s, 'work_tok_s': node.work_tok / cfg.measure_s,
            'own_mean': sum(own) / n, 'own_p90': pct(own, .9), 'own_p99': pct(own, .99), 'own_max': max(own, default=0),
            'run_lr': sum(x['run_lr'] for x in rows) / n / C * 100, 'ws': sum(x['ws'] for x in rows) / n / C * 100,
            'staged': sum(x['staged'] for x in rows) / n / C * 100, 'handoff': sum(x['handoff'] for x in rows) / n / C * 100,
            'lent': sum(x['lent'] for x in rows) / n / C * 100, 'lent_max': max((x['lent'] for x in rows), default=0) / C * 100,
            'cache': sum(x['cache'] for x in rows) / n / C * 100,
            'n_run': sum(x['n_run'] for x in rows) / n, 'n_wait': sum(x['n_wait'] for x in rows) / n,
            'n_load': sum(x['n_load'] for x in rows) / n}
    for d in sim.ds:
        rows = [s[d.name] for s in sim.samples]
        out[d.name] = {'active': sum(x['active'] for x in rows) / n, 'queue': sum(x['queue'] for x in rows) / n,
                       'res': sum(x['res'] for x in rows) / n}
    hits = [r for r in win if r.reuse]
    out['local_hit_share'] = sum(r.local_hit for r in hits) / max(1, sum(r.reuse for r in hits))
    return out


def run(cfg, traces=None):
    return summarize(Sim(cfg, traces or workload.load()).run())
