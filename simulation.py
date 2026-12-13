"""Algorithm-agnostic simulation engine."""

import math
import random

import layout
from constants import TRAVEL_SPEED, PAUSE_DUR, ARRIVAL_SLOW_FACTOR, C_NODE_LEADER
from models import Node, Message
from utils import ring_sizes
from algorithms import MODULES


def _worst_bidir(uids):
    """Return UIDs arranged for the worst case of bidirectional phase-based
    algorithms (Hirschberg-Sinclair and Franklin).

    Uses the bit-reversal permutation: positions are sorted by the reversal
    of their L-bit binary index (L = ⌈log₂ n⌉), and the largest ID is
    assigned to the position with the smallest bit-reversed rank.

    This maximises the number of level-k local maxima at every scale 2^k,
    forcing the maximum number of phases / rounds and generating the most
    messages.  For n=8: position order [0,4,2,6,1,5,3,7] → ring [8,4,6,2,7,3,5,1].

    HS:      worst-case messages = 3n log₂n + 2n  (for n = 2^L)
    Franklin: worst-case messages = 2n (⌈log₂n⌉ + 1)  (every round costs 2n)
    """
    n = len(uids)
    s = sorted(uids, reverse=True)
    L = max(1, (n - 1).bit_length())
    def _bit_rev(i):
        return int(format(i, f'0{L}b')[::-1], 2)
    order = sorted(range(n), key=_bit_rev)
    result = [None] * n
    for rank, pos in enumerate(order):
        result[pos] = s[rank]
    return result


def _worst_vlt(uids):
    """Worst case for VLT: Fibonacci cascade construction.

    Places k Fibonacci-number local minima evenly around the ring, each with a
    carefully chosen large value at its CCW neighbor so that probes travel CW.
    The rank sequences are chosen so that each phase reduces active nodes by the
    Fibonacci recurrence (F(m)→F(m-1)→…→1), maximising phase count and total
    messages.  Empirically verified to achieve the theoretical peak:
      k=8 (n≥24): 8n messages  (e.g. n=32 → 256, n=64 → 512)
    """
    n = len(uids)
    s = sorted(uids, reverse=True)

    # Verified rank sequences: rank_seq[i] is the rank within the top-k UIDs
    # (1 = smallest of top-k, k = largest) assigned to CCW neighbor of local-min i.
    # Indexing into s (sorted descending, s[0]=largest): s[k - rank_seq[i]]
    RANK_SEQS = {
        2: [1, 2],
        3: [1, 2, 3],
        5: [2, 3, 5, 1, 4],
        8: [4, 7, 3, 5, 8, 1, 6, 2],
    }
    # Choose the largest Fibonacci k that leaves room (need 2k distinct positions)
    k = 2
    for f in (2, 3, 5, 8):
        if f <= n // 3:
            k = f
    rank_seq = RANK_SEQS[k]

    positions = [round(i * n / k) % n for i in range(k)]
    ccw_pos   = [(p - 1 + n) % n for p in positions]

    result = [None] * n
    # Assign top-k UIDs to CCW neighbors using rank_seq (rank 1 = smallest of top-k)
    for i in range(k):
        result[ccw_pos[i]] = s[k - rank_seq[i]]
    # Assign the k smallest UIDs to the local-minimum positions
    smallest = sorted(uids)
    for i, p in enumerate(positions):
        result[p] = smallest[i]
    # Fill remaining positions with the middle UIDs
    used           = set(positions) | set(ccw_pos)
    remaining_pos  = [p for p in range(n) if p not in used]
    used_vals      = set(result[p] for p in used)
    middle_vals    = [v for v in sorted(uids) if v not in used_vals]
    for p, v in zip(remaining_pos, middle_vals):
        result[p] = v
    return result


class Simulation:
    def __init__(self, n, seed=None, num_initiators=None, algorithm='le_lann', scenario='random',
                 ir_id_range=1, initiator_mask=None, uids=None, sync=False):
        self.n              = n
        self.seed           = seed
        self.algorithm      = algorithm
        self.scenario       = scenario
        self.ir_id_range    = max(1, ir_id_range)   # Itai-Rodeh: IDs drawn from [0, ir_id_range]
        self._override_uids = list(uids) if uids is not None else None
        self.sync           = sync   # True = uniform link delays (synchronous network)
        self.speed          = 5.0
        # Resolve initiator count: mask takes priority, then explicit count, then all
        if initiator_mask is not None and len(initiator_mask) == n:
            self.initiator_mask = list(initiator_mask)
            self.num_initiators = sum(self.initiator_mask)
        else:
            self.initiator_mask = None
            self.num_initiators = n if num_initiators is None else max(1, min(n, num_initiators))
        self.paused         = False
        self.stats          = dict(created=0, forwards=0, discards=0)
        self.elapsed        = 0.0
        self._init()

    def _init(self):
        self.phase     = 'ready'   # 'ready' | 'running' | 'done'
        self.leader    = None
        self.messages  = []
        self.highlight = None      # {'line': str, 'node': Node, 'timer': float}

        ring_r, node_r, _ = ring_sizes(self.n)
        rng = random.Random(self.seed)
        if self._override_uids and len(self._override_uids) == self.n:
            uids = list(self._override_uids)
        else:
            uids = rng.sample(range(10, 9999), self.n)
            if self.scenario == 'best':
                if self.algorithm == 'franklin2':
                    uids = _worst_bidir(uids)        # bit-reversal = best case for CR bidir
                elif self.algorithm in ('alternate', 'hp'):
                    uids = sorted(uids, reverse=True) # descending = best: alternate ≈2N, hp 2N (plus N inform)
                else:
                    uids = sorted(uids)
            elif self.scenario == 'worst':
                if self.algorithm in ('hs', 'franklin', 'alternate', 'peterson', 'dkr', 'krs', 'hp'):
                    uids = _worst_bidir(uids)        # bit-reversal = worst case (hp, alternate: worst found empirically)
                elif self.algorithm == 'vlt':
                    uids = _worst_vlt(uids)          # Fibonacci cascade = worst case for VLT
                elif self.algorithm == 'bodlaender_van_leeuwen_d':
                    # Alternating high-low: maximises peaks (N/2) and probe travel distances.
                    # Even positions get the upper half of IDs (peaks), odd positions the lower
                    # half (valleys). Probes travel 2, 4, 6, …, N hops → Σ = N(N/2+1)/2 = O(N²).
                    su = sorted(uids)
                    hi = su[self.n // 2:]            # upper (ceil(N/2)) IDs → peaks
                    lo = su[:self.n // 2]            # lower (floor(N/2)) IDs → valleys
                    result = [None] * self.n
                    for i, h in enumerate(hi):
                        result[2 * i] = h
                    for i, l in enumerate(lo):
                        result[2 * i + 1] = l
                    uids = result
                else:
                    uids = sorted(uids, reverse=True)

            # Remap generated UIDs to 1..n, preserving relative order
            rank = {uid: i + 1 for i, uid in enumerate(sorted(set(uids)))}
            uids = [rank[uid] for uid in uids]

        self._async_link_speeds = [rng.uniform(0.4, 2.0) * TRAVEL_SPEED for _ in range(self.n)]
        if self.sync:
            self.link_speeds = [TRAVEL_SPEED] * self.n
        else:
            self.link_speeds = list(self._async_link_speeds)

        # These algorithms require every node to initiate
        if self.algorithm in ('hs', 'franklin', 'franklin2', 'dkr', 'itai_rodeh', 'peterson', 'alternate', 'hp', 'rks', 'krs', 'vlt', 'bodlaender_van_leeuwen_p', 'bodlaender_van_leeuwen_d'):
            initiator_indices = set(range(self.n))
            self.num_initiators = self.n
        elif self.initiator_mask is not None:
            initiator_indices = {i for i, v in enumerate(self.initiator_mask) if v}
        else:
            initiator_indices = set(rng.sample(range(self.n), self.num_initiators))

        self.nodes = []
        for i in range(self.n):
            angle = 2 * math.pi * i / self.n - math.pi / 2
            x = layout.RING_CX + ring_r * math.cos(angle)
            y = layout.RING_CY + ring_r * math.sin(angle)
            self.nodes.append(Node(i, uids[i], x, y, node_r,
                                   is_initiator=(i in initiator_indices)))

        MODULES[self.algorithm].init_messages(self)

    def reposition_nodes(self):
        """Recompute node positions after a window resize."""
        ring_r, node_r, _ = ring_sizes(self.n)
        for node in self.nodes:
            angle  = 2 * math.pi * node.idx / self.n - math.pi / 2
            node.x = layout.RING_CX + ring_r * math.cos(angle)
            node.y = layout.RING_CY + ring_r * math.sin(angle)
            node.r = node_r

    def start(self):
        if self.phase == 'ready':
            self.phase     = 'running'
            self.highlight = {'line': 'init', 'node': None, 'timer': PAUSE_DUR * 2}

    def set_sync(self, sync):
        """Switch between synchronous and asynchronous link speeds, updating
        any messages already queued or in transit."""
        self.sync = sync
        self.link_speeds = ([TRAVEL_SPEED] * self.n if sync
                            else list(self._async_link_speeds))
        for msg in self.messages:
            link_idx = msg.src.idx if msg.direction == 'cw' else msg.dst.idx
            msg.link_speed = self.link_speeds[link_idx]

    def reset(self):
        self.stats   = dict(created=0, forwards=0, discards=0)
        self.elapsed = 0.0
        self._init()

    # ── Internal helpers ───────────────────────────────────────────────────────
    def _forward(self, msg, node):
        """Spawn a new CW message forwarding msg.value from node to its successor."""
        nxt = self.nodes[(node.idx + 1) % self.n]
        self.messages.append(Message(msg.value, node, nxt, self.link_speeds[node.idx]))
        self.stats['created']  += 1
        self.stats['forwards'] += 1

    def _on_arrive(self, msg):
        node         = msg.dst
        node.pending = msg.value
        msg.state    = 'arriving'
        msg.timer    = PAUSE_DUR
        MODULES[self.algorithm].on_arrive(self, msg)

    # ── Main update loop ───────────────────────────────────────────────────────
    def update(self, dt):
        for node in self.nodes:
            node.update(dt)

        if self.highlight:
            self.highlight['timer'] -= dt * self.speed
            if self.highlight['timer'] <= 0:
                self.highlight = None

        if not self.paused and (self.phase == 'running' or
                                (self.phase == 'done' and self.messages)):
            self.elapsed += dt

        if self.paused or self.phase == 'ready':
            return

        arriving = any(m.state == 'arriving' for m in self.messages)
        slow = ARRIVAL_SLOW_FACTOR if arriving else 1.0
        edt  = dt * self.speed * slow
        keep = []

        for msg in self.messages:
            if msg.state == 'traveling':
                msg.prog += msg.link_speed * edt
                if msg.prog >= 1.0:
                    msg.prog = 1.0
                    self._on_arrive(msg)
                keep.append(msg)

            elif msg.state == 'arriving':
                msg.timer -= dt * self.speed
                if msg.timer > 0:
                    keep.append(msg)
                else:
                    msg.dst.pending = None; msg.dst.pending_struck = False
                    self._execute_deferred(msg)
                    # 'forward' and algorithm-specific actions don't re-add the message;
                    # 'discard' and 'leader' do, so check after dispatch.
                    # 'traveling' covers messages re-routed in-place (e.g. HS inform relay).
                    if msg.state in ('discarded', 'leader', 'traveling'):
                        keep.append(msg)

            elif msg.state == 'discarded':
                msg.timer -= edt
                msg.opacity = max(0, int(255 * msg.timer / msg._discard_dur))
                if msg.timer > 0:
                    keep.append(msg)

            elif msg.state == 'leader':
                msg.timer -= edt
                if msg.timer > 0:
                    keep.append(msg)
                else:
                    msg.dst.pending = None; msg.dst.pending_struck = False

        self.messages = keep

    def _execute_deferred(self, msg):
        """Dispatch a message's deferred action after the arrival pause."""
        if msg.deferred == 'forward':
            self._forward(msg, msg.dst)

        elif msg.deferred == 'discard':
            self.stats['discards'] += 1
            msg.state        = 'discarded'
            msg.timer        = PAUSE_DUR * 1.2
            msg._discard_dur = msg.timer
            msg.opacity      = 255

        elif msg.deferred == 'leader':
            if self.phase == 'done':
                # A leader was already elected; discard this duplicate
                self.stats['discards'] += 1
                msg.state        = 'discarded'
                msg.timer        = PAUSE_DUR * 1.2
                msg._discard_dur = msg.timer
                msg.opacity      = 255
                return
            msg.dst.state = 'leader'
            self.leader   = msg.dst
            self.phase    = 'done'
            msg.state     = 'leader'
            msg.timer     = 1.5
            msg.dst.trigger_flash(C_NODE_LEADER, 1.5)

        else:
            # Delegate algorithm-specific deferred actions
            algo = MODULES[self.algorithm]
            if hasattr(algo, 'handle_deferred'):
                algo.handle_deferred(self, msg)
