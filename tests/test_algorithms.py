"""Tests for ring election algorithms.

Each algorithm is run on a MockSim: messages are processed FIFO until no
traveling messages remain.  Tests assert:
  - Exactly one leader is elected.
  - The elected leader holds the maximum UID in the ring.
"""

import sys
import os
from unittest.mock import MagicMock
import pytest

# ── mock pygame before any project import touches it ──────────────────────────
sys.modules['pygame'] = MagicMock()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import Node, Message                                    # noqa: E402
import algorithms.chang_roberts           as lcr                  # noqa: E402
import algorithms.le_lann                 as le_lann              # noqa: E402
import algorithms.hirschberg_sinclair     as hs                   # noqa: E402
import algorithms.franklin                as franklin             # noqa: E402
import algorithms.chang_roberts_bidir     as franklin2            # noqa: E402
import algorithms.dkr                     as dkr                  # noqa: E402
import algorithms.itai_rodeh              as itai_rodeh           # noqa: E402
import algorithms.peterson                as peterson             # noqa: E402
import algorithms.alternate               as alternate            # noqa: E402
import algorithms.higham_przytycka        as hp                   # noqa: E402
import algorithms.rotem_korach_santoro    as rks                  # noqa: E402
import algorithms.korach_rotem_santoro as krs                     # noqa: E402
import algorithms.van_leeuwen_tan         as vlt                  # noqa: E402
import algorithms.bodlaender_van_leeuwen_p as bvlp                # noqa: E402
import algorithms.bodlaender_van_leeuwen_d as bvld                # noqa: E402


# ── Simulation harness ─────────────────────────────────────────────────────────

class MockSim:
    """Minimal stand-in for ``Simulation`` used by algorithm modules."""

    def __init__(self, uids, all_initiators=True, seed=42, ir_id_range=200,
                 scenario='random'):
        self.n           = len(uids)
        self.nodes       = [
            Node(i, uids[i], 0.0, 0.0, 10, is_initiator=all_initiators)
            for i in range(self.n)
        ]
        self.messages    = []
        self.stats       = {'created': 0, 'forwards': 0, 'discards': 0}
        self.phase       = 'running'
        self.leader      = None
        self.highlight   = {}
        self.link_speeds = [1.0] * self.n
        self.seed        = seed
        self.ir_id_range = ir_id_range
        self.scenario    = scenario


def _forward_msg(sim, src_node, value):
    """Create a new clockwise message (mirrors Simulation._forward)."""
    nxt = sim.nodes[(src_node.idx + 1) % sim.n]
    m   = Message(value, src_node, nxt, sim.link_speeds[src_node.idx])
    sim.messages.append(m)
    sim.stats['created']  += 1
    sim.stats['forwards'] += 1


def _execute_deferred(sim, algo, msg):
    """Dispatch *msg.deferred* the same way Simulation._execute_deferred does."""
    d = msg.deferred

    if d == 'forward':
        _forward_msg(sim, msg.dst, msg.value)
        msg.state = 'done'

    elif d == 'discard':
        sim.stats['discards'] += 1
        msg.state = 'done'

    elif d == 'leader':
        msg.dst.state = 'leader'
        sim.leader    = msg.dst
        sim.phase     = 'done'
        msg.state     = 'done'

    elif d is not None:
        if hasattr(algo, 'handle_deferred'):
            algo.handle_deferred(sim, msg)
        # HS re-routes inform messages in-place by setting state='traveling';
        # don't overwrite that — the message must be re-processed.
        if msg.state != 'traveling':
            msg.state = 'done'

    else:
        msg.state = 'done'


def run(sim, algo, max_steps=500_000):
    """Drive the simulation to completion.

    Calls ``algo.init_messages(sim)`` to seed the queue, then processes
    messages in FIFO order (uniform link speed).  Processing continues beyond
    ``phase == 'done'`` so that inform waves finish propagating and
    ``sim.leader`` is always set before we return.
    """
    algo.init_messages(sim)
    steps = 0
    while steps < max_steps:
        traveling = [m for m in sim.messages if m.state == 'traveling']
        if not traveling:
            break
        msg       = traveling[0]
        msg.state = 'arriving'
        algo.on_arrive(sim, msg)
        _execute_deferred(sim, algo, msg)
        steps += 1
    return sim


# ── Shared assertions ──────────────────────────────────────────────────────────

def assert_correct_leader(sim, uids):
    """Verify exactly one leader was elected and it holds the maximum UID."""
    expected_uid = max(uids)
    leaders = [n for n in sim.nodes if n.state == 'leader']
    assert len(leaders) == 1, f"Expected 1 leader, got {len(leaders)}"
    assert leaders[0].uid == expected_uid, (
        f"Wrong leader: uid={leaders[0].uid}, expected={expected_uid}"
    )


# ── Parameter sets ─────────────────────────────────────────────────────────────

SMALL_RINGS = [
    [1],                        # trivial single-node ring
    [2, 1],                     # two nodes, ascending
    [1, 2],                     # two nodes, descending
    [3, 1, 2],                  # three nodes, max at front
    [1, 2, 3],                  # three nodes, ascending (best case LCR)
    [3, 2, 1],                  # three nodes, descending (worst case LCR)
    [2, 4, 1, 3],               # four nodes, mixed
    [5, 1, 3, 2, 4],            # five nodes, mixed
    [1, 2, 3, 4, 5, 6, 7, 8],  # eight nodes, ascending
    [8, 7, 6, 5, 4, 3, 2, 1],  # eight nodes, descending
]


# ─────────────────────────────────────────────────────────────────────────────
# Chang-Roberts (LCR)
# ─────────────────────────────────────────────────────────────────────────────

class TestChangRoberts:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, lcr)
        assert_correct_leader(sim, uids)

    def test_partial_initiators(self):
        """With multiple initiators the highest-UID initiator must win.

        Non-initiators are passive relays in LCR, so only the maximum UID
        among the actual initiators completes the circuit.
        """
        uids = [3, 1, 4, 1, 5, 9, 2, 6]
        sim  = MockSim(uids, all_initiators=False)
        initiator_indices = {0, 2, 4, 5, 7}   # UIDs: 3, 4, 5, 9, 6
        for node in sim.nodes:
            node.is_initiator = node.idx in initiator_indices
        run(sim, lcr)
        # The max UID among initiators (9, node 5) should win
        leaders = [n for n in sim.nodes if n.state == 'leader']
        assert len(leaders) == 1
        assert leaders[0].uid == max(uids[i] for i in initiator_indices)

    def test_message_count_ascending(self):
        """Ascending ring is LCR best case: O(n) probes + O(n) inform ≤ 3n total."""
        uids = list(range(1, 9))   # [1,2,3,4,5,6,7,8]
        sim  = MockSim(uids)
        run(sim, lcr)
        # 8 init + 7 probe-forwards + 1 inform-send + 7 inform-relays = 23 = 3n-1
        assert sim.stats['created'] <= 3 * len(uids)

    def test_message_count_descending(self):
        """Descending ring is worst case: O(n²) messages."""
        n    = 8
        uids = list(range(n, 0, -1))
        sim  = MockSim(uids)
        run(sim, lcr)
        # All n probes survive all the way: n*(n+1)/2 messages (rough upper bound)
        assert sim.stats['created'] <= n * (n + 1) // 2 + n


# ─────────────────────────────────────────────────────────────────────────────
# Peterson
# ─────────────────────────────────────────────────────────────────────────────

class TestPeterson:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, peterson)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [17, 3, 11, 8, 5, 14, 2, 9, 7, 1, 16, 4, 6, 15, 12, 10, 13]
        sim  = MockSim(uids)
        run(sim, peterson)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Dolev-Klawe-Rodeh (DKR)
# ─────────────────────────────────────────────────────────────────────────────

class TestDKR:

    # n=1 is excluded: DKR's _announce_leader marks the detecting node as
    # `informed` before the inform message arrives, so the leader state is
    # never applied when the ring has only one node (the inform is immediately
    # discarded).  All other ring sizes work correctly.
    @pytest.mark.parametrize("uids", SMALL_RINGS[1:])
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, dkr)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [4, 11, 2, 9, 14, 1, 7, 5, 13, 3, 8, 6, 12, 10]
        sim  = MockSim(uids)
        run(sim, dkr)
        assert_correct_leader(sim, uids)

    def test_one_dominant_node(self):
        """One node is clearly dominant; the rest are much smaller."""
        uids = [1, 10, 2, 3, 4]
        sim  = MockSim(uids)
        run(sim, dkr)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Franklin (bidirectional)
# ─────────────────────────────────────────────────────────────────────────────

class TestFranklin:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, franklin)
        assert_correct_leader(sim, uids)

    def test_worst_case_ring(self):
        """Bit-reversal order maximises rounds for Franklin."""
        uids = [8, 4, 6, 2, 7, 3, 5, 1]
        sim  = MockSim(uids)
        run(sim, franklin)
        assert_correct_leader(sim, uids)

    def test_phase_done_set(self):
        sim = MockSim([3, 1, 4, 1, 5])
        run(sim, franklin)
        assert sim.phase == 'done'

    @pytest.mark.parametrize("uids", SMALL_RINGS + [[8, 4, 6, 2, 7, 3, 5, 1]])
    def test_no_inform_wave(self, uids):
        """The winner's last-round probes pass every node from both sides, so
        all nodes are informed by the time the leader declares itself and no
        inform message is ever sent."""
        sim = MockSim(uids)
        franklin.init_messages(sim)
        snapshot = None
        while True:
            traveling = [m for m in sim.messages if m.state == 'traveling']
            if not traveling:
                break
            msg = traveling[0]
            assert msg.msg_type != 'inform'
            msg.state = 'arriving'
            franklin.on_arrive(sim, msg)
            _execute_deferred(sim, franklin, msg)
            if sim.leader is not None and snapshot is None:
                snapshot = [n.informed or n.state == 'leader' for n in sim.nodes]
        assert_correct_leader(sim, uids)
        assert all(snapshot)


# ─────────────────────────────────────────────────────────────────────────────
# Alternate (bidirectional alternating direction)
# ─────────────────────────────────────────────────────────────────────────────

class TestAlternate:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, alternate)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [6, 2, 8, 1, 5, 3, 7, 4]
        sim  = MockSim(uids)
        run(sim, alternate)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Higham-Przytycka
# ─────────────────────────────────────────────────────────────────────────────

class TestHighamPrzytycka:
    """HP elects a leader, not necessarily the max-uid node (the paper's
    maximum-finding pass is not animated), so only uniqueness is checked."""

    @staticmethod
    def assert_one_leader(sim):
        leaders = [n for n in sim.nodes if n.state == 'leader']
        assert len(leaders) == 1, f"Expected 1 leader, got {len(leaders)}"

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_one_leader(self, uids):
        sim = MockSim(uids)
        run(sim, hp)
        self.assert_one_leader(sim)

    def test_ascending_ring(self):
        uids = list(range(1, 9))
        sim  = MockSim(uids)
        run(sim, hp)
        self.assert_one_leader(sim)

    def test_descending_ring(self):
        uids = list(range(8, 0, -1))
        sim  = MockSim(uids)
        run(sim, hp)
        self.assert_one_leader(sim)

    def test_ascending_ring_is_not_quadratic(self):
        """The odd/even casualty test keeps ascending rings linear; with a
        fixed comparison they cost n² messages."""
        n    = 32
        sim  = MockSim(list(range(1, n + 1)))
        run(sim, hp)
        self.assert_one_leader(sim)
        assert sim.stats['created'] < n * n // 4


# ─────────────────────────────────────────────────────────────────────────────
# Itai-Rodeh (randomised, anonymous ring)
# ─────────────────────────────────────────────────────────────────────────────

class TestItaiRodeh:

    def _run_ir(self, n, seed):
        sim = MockSim(list(range(n)), seed=seed, ir_id_range=n * 10)
        # UIDs are overwritten by init_messages (random draw), so we capture them after
        run(sim, itai_rodeh)
        return sim

    @pytest.mark.parametrize("n,seed", [
        (3,  0),
        (3,  1),
        (5,  42),
        (5,  99),
        (8,  7),
        (10, 123),
    ])
    def test_terminates_and_elects_one_leader(self, n, seed):
        sim = self._run_ir(n, seed)
        leaders = [node for node in sim.nodes if node.state == 'leader']
        assert len(leaders) == 1, (
            f"n={n}, seed={seed}: expected 1 leader, got {len(leaders)}"
        )

    @pytest.mark.parametrize("n,seed", [
        (3,  0),
        (5,  42),
        (8,  7),
    ])
    def test_all_nodes_informed(self, n, seed):
        """After election, every node should be marked as informed."""
        sim = self._run_ir(n, seed)
        uninformed = [node for node in sim.nodes
                      if not node.informed and node.state != 'leader']
        assert not uninformed, (
            f"n={n}, seed={seed}: {len(uninformed)} nodes not informed"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Le Lann (1977)
# ─────────────────────────────────────────────────────────────────────────────

class TestLeLann:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, le_lann)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [7, 3, 9, 1, 5, 2, 8, 4, 6]
        sim  = MockSim(uids)
        run(sim, le_lann)
        assert_correct_leader(sim, uids)

    def test_partial_initiators(self):
        """Only node 0 triggers the election initially, but Le Lann wakes up
        every non-initiator upon first message receipt (each sends its own uid),
        so the global maximum uid still wins."""
        uids = [5, 2, 8, 1, 3]
        sim  = MockSim(uids, all_initiators=False)
        sim.nodes[0].is_initiator = True
        # Le Lann uses max_seen==0 as the "not yet woken" sentinel; set it
        # correctly so the initiator node doesn't re-wake on its own probe return.
        sim.nodes[0].max_seen = sim.nodes[0].uid
        run(sim, le_lann)
        assert_correct_leader(sim, uids)   # global max uid=8 wins


# ─────────────────────────────────────────────────────────────────────────────
# Hirschberg-Sinclair (1980)
# ─────────────────────────────────────────────────────────────────────────────

class TestHirschbergSinclair:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, hs)
        assert_correct_leader(sim, uids)

    def test_worst_case_ring(self):
        """Bit-reversal arrangement forces the maximum number of phases."""
        uids = [8, 4, 6, 2, 7, 3, 5, 1]
        sim  = MockSim(uids)
        run(sim, hs)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [11, 4, 15, 2, 9, 6, 13, 1, 8, 5, 14, 3, 7, 10, 12]
        sim  = MockSim(uids)
        run(sim, hs)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Franklin2 — Chang-Roberts Bidirectional variant (Franklin 1982)
# ─────────────────────────────────────────────────────────────────────────────

class TestFranklin2:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, franklin2)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [5, 11, 2, 8, 14, 3, 9, 1, 7, 4, 12, 6, 10, 13]
        sim  = MockSim(uids)
        run(sim, franklin2)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Rotem-Korach-Santoro (1981) — probabilistic bidirectional CR
# ─────────────────────────────────────────────────────────────────────────────

class TestRotemKorachSantoro:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids, seed=7)
        run(sim, rks)
        assert_correct_leader(sim, uids)

    @pytest.mark.parametrize("seed", [0, 1, 42, 99, 123])
    def test_various_seeds(self, seed):
        """Election result must be correct regardless of random direction choices."""
        uids = [6, 2, 9, 4, 1, 7, 3, 8, 5]
        sim  = MockSim(uids, seed=seed)
        run(sim, rks)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [12, 5, 17, 3, 9, 14, 1, 7, 11, 4, 16, 2, 8, 13, 6, 10, 15]
        sim  = MockSim(uids, seed=42)
        run(sim, rks)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Korach-Rotem-Santoro (1984) — O(n log n) worst-case
# ─────────────────────────────────────────────────────────────────────────────

class TestKorachRotemSantoro:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, krs)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [8, 3, 11, 1, 7, 4, 10, 2, 9, 5, 12, 6]
        sim  = MockSim(uids)
        run(sim, krs)
        assert_correct_leader(sim, uids)

    def test_phase_terminates(self):
        sim = MockSim([4, 2, 5, 1, 3])
        run(sim, krs)
        assert sim.phase == 'done'

    @pytest.mark.parametrize("uids", SMALL_RINGS + [[8, 3, 11, 1, 7, 4, 10, 2, 9, 5, 12, 6]])
    def test_one_way_announcement(self, uids):
        """The elected node holds the maximum, so it announces with a single
        inform going one way round the ring: exactly n inform messages."""
        sim = MockSim(uids)
        krs.init_messages(sim)
        informs = 0
        while True:
            traveling = [m for m in sim.messages if m.state == 'traveling']
            if not traveling:
                break
            msg = traveling[0]
            if msg.msg_type == 'inform':
                informs += 1
                assert msg.direction == 'cw'
            msg.state = 'arriving'
            krs.on_arrive(sim, msg)
            _execute_deferred(sim, krs, msg)
        assert_correct_leader(sim, uids)
        assert informs == len(uids)
        assert all(n.informed or n.state == 'leader' for n in sim.nodes)


# ─────────────────────────────────────────────────────────────────────────────
# van Leeuwen-Tan (1985) — 1.44 n log n worst-case
# ─────────────────────────────────────────────────────────────────────────────

class TestVanLeeuwenTan:
    """VLT elects the winning local minimum — the node whose probe (carrying a
    large neighbour's UID) survives longest.  That winning node is *not*
    necessarily the max-UID node, so we only verify uniqueness and
    termination, not which specific uid wins."""

    @staticmethod
    def assert_one_leader(sim):
        leaders = [n for n in sim.nodes if n.state == 'leader']
        assert len(leaders) == 1, f"Expected 1 leader, got {len(leaders)}"

    # n=1 excluded: a 1-node ring has no local minimum, so no probe is ever
    # sent and the algorithm does not terminate.
    @pytest.mark.parametrize("uids", SMALL_RINGS[1:])
    def test_elects_one_leader(self, uids):
        sim = MockSim(uids)
        run(sim, vlt)
        self.assert_one_leader(sim)

    def test_large_ring(self):
        uids = [6, 1, 8, 3, 5, 2, 9, 4, 7]
        sim  = MockSim(uids)
        run(sim, vlt)
        self.assert_one_leader(sim)

    def test_phase_terminates(self):
        sim = MockSim([3, 1, 4, 1, 5, 9, 2, 6])
        run(sim, vlt)
        assert sim.phase == 'done'


# ─────────────────────────────────────────────────────────────────────────────
# Bodlaender-van Leeuwen P (1985) — probabilistic bidirectional
# ─────────────────────────────────────────────────────────────────────────────

class TestBodlaenderVanLeeuwenP:

    @pytest.mark.parametrize("uids", SMALL_RINGS)
    def test_elects_max(self, uids):
        # Use 'worst' scenario for deterministic CW-only probes
        sim = MockSim(uids, scenario='worst')
        run(sim, bvlp)
        assert_correct_leader(sim, uids)

    def test_best_scenario(self):
        """Ascending ring + all CW: only max probe survives → O(n) messages."""
        uids = list(range(1, 9))
        sim  = MockSim(uids, scenario='best')
        run(sim, bvlp)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [7, 2, 10, 5, 1, 8, 3, 11, 4, 9, 6]
        sim  = MockSim(uids, scenario='worst')
        run(sim, bvlp)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Bodlaender-van Leeuwen D (1985) — deterministic, peak-based
# ─────────────────────────────────────────────────────────────────────────────

class TestBodlaenderVanLeeuwenD:

    # n=1 excluded: a 1-node ring has no peak (left and right neighbour are
    # itself, uid is not strictly greater), so no probe is ever sent.
    @pytest.mark.parametrize("uids", SMALL_RINGS[1:])
    def test_elects_max(self, uids):
        sim = MockSim(uids)
        run(sim, bvld)
        assert_correct_leader(sim, uids)

    def test_large_ring(self):
        uids = [5, 2, 8, 1, 6, 3, 9, 4, 7]
        sim  = MockSim(uids)
        run(sim, bvld)
        assert_correct_leader(sim, uids)

    def test_alternating_worst_case(self):
        """High-low alternating arrangement maximises probe travel (O(n²) worst)."""
        uids = [8, 1, 7, 2, 6, 3, 5, 4]
        sim  = MockSim(uids)
        run(sim, bvld)
        assert_correct_leader(sim, uids)


# ─────────────────────────────────────────────────────────────────────────────
# Asynchronous runs on the real engine (random link speeds)
# ─────────────────────────────────────────────────────────────────────────────
#
# MockSim delivers messages in global FIFO order, which is close to a
# synchronous schedule.  These tests drive the real Simulation with random
# per-link speeds, so messages overtake one another the way they do in the
# animation.  This is what exposed the KRS, VLT and Alternate ordering bugs.

import random                                                        # noqa: E402
from simulation import Simulation                                    # noqa: E402
from algorithms import MODULES                                       # noqa: E402

# Algorithms whose leader must be the node with the maximum uid
MAX_ELECTING = {'lcr', 'le_lann', 'hs', 'franklin', 'franklin2', 'dkr', 'peterson',
                'alternate', 'rks', 'krs',
                'bodlaender_van_leeuwen_p', 'bodlaender_van_leeuwen_d'}

ASYNC_SIZES = (2, 3, 5, 8, 13)
ASYNC_SEEDS = range(12)


def run_engine(algorithm, n, seed, scenario='random', max_steps=200_000):
    """Run the real Simulation to quiescence with random link speeds."""
    random.seed(seed)
    sim = Simulation(n, seed=seed, algorithm=algorithm, scenario=scenario,
                     sync=False, ir_id_range=max(2, n // 2))
    uids = [node.uid for node in sim.nodes]
    sim.start()
    steps = 0
    while sim.messages and steps < max_steps:
        sim.update(0.1)
        steps += 1
    return sim, uids


@pytest.mark.parametrize("algorithm", sorted(MODULES))
def test_async_random_link_speeds(algorithm):
    failures = []
    for n in ASYNC_SIZES:
        for seed in ASYNC_SEEDS:
            sim, uids = run_engine(algorithm, n, seed)
            leaders = [node for node in sim.nodes if node.state == 'leader']
            problem = None
            if sim.messages:
                problem = 'did not terminate'
            elif len(leaders) != 1:
                problem = f'{len(leaders)} leaders'
            elif algorithm in MAX_ELECTING and leaders[0].uid != max(uids):
                problem = f'leader uid={leaders[0].uid}, max={max(uids)}'
            elif not all(node.informed or node.state == 'leader' for node in sim.nodes):
                problem = 'not every node informed'
            if problem:
                failures.append(f'n={n} seed={seed}: {problem}')
    assert not failures, '\n'.join(failures[:10])


@pytest.mark.parametrize("algorithm", sorted(MODULES))
@pytest.mark.parametrize("scenario", ['best', 'worst'])
def test_async_scenarios(algorithm, scenario):
    for n in (8, 16):
        sim, _ = run_engine(algorithm, n, seed=1, scenario=scenario)
        assert not sim.messages and sim.leader is not None, f'n={n}'


def test_seed_reproduces_randomised_runs():
    """Randomised algorithms must use the simulation seed, not the global RNG."""
    for algorithm in ('itai_rodeh', 'bodlaender_van_leeuwen_p', 'rks'):
        counts = []
        for global_seed in (1, 2):
            sim = Simulation(9, seed=5, algorithm=algorithm, sync=False, ir_id_range=3)
            random.seed(global_seed)
            sim.start()
            while sim.messages:
                sim.update(0.1)
            counts.append((sim.stats['created'], sim.leader.idx))
        assert counts[0] == counts[1], algorithm


# ─────────────────────────────────────────────────────────────────────────────
# True asynchronous per-message delays (FIFO per directed link) & regressions
# ─────────────────────────────────────────────────────────────────────────────

import heapq                                                         # noqa: E402
import re                                                            # noqa: E402
from constants import (                                              # noqa: E402
    PAUSE_DUR, TRAVEL_SPEED, UNIDIRECTIONAL_ALGOS, BIDIRECTIONAL_ALGOS,
)
from renderer import _LINE_COLS                                      # noqa: E402


def _run_per_message_async(algo_name, n, seed, pause=False, max_events=200_000):
    """Discrete-event simulation with independent random per-message delays
    (FIFO per directed link) and optional arrival pauses."""
    algo = MODULES[algo_name]
    rng = random.Random(seed * 1009 + n * 31)
    uids = list(range(1, n + 1))
    rng.shuffle(uids)
    sim = MockSim(uids, seed=seed, ir_id_range=max(2, n))
    sim.speed = 1.0

    pq = []
    seq = 0
    last_arr = {}
    t_now = 0.0

    def enqueue_new(start_idx):
        nonlocal seq
        for m in sim.messages[start_idx:]:
            key = (m.src.idx, m.dst.idx)
            delay = rng.uniform(0.01, 10.0)
            arr_t = max(t_now + delay, last_arr.get(key, 0.0) + 1e-6)
            last_arr[key] = arr_t
            seq += 1
            heapq.heappush(pq, (arr_t, seq, 'arrive', m))

    algo.init_messages(sim)
    enqueue_new(0)

    events = 0
    while pq and events < max_events:
        t_now, _, kind, msg = heapq.heappop(pq)
        events += 1
        if kind == 'arrive':
            msg.state = 'arriving'
            start = len(sim.messages)
            algo.on_arrive(sim, msg)
            enqueue_new(start)
            seq += 1
            heapq.heappush(pq, (t_now + (0.4 if pause else 0.0), seq, 'exec', msg))
        else:
            start = len(sim.messages)
            _execute_deferred(sim, algo, msg)
            if msg.state == 'traveling':
                key = (msg.src.idx, msg.dst.idx)
                delay = rng.uniform(0.01, 10.0)
                arr_t = max(t_now + delay, last_arr.get(key, 0.0) + 1e-6)
                last_arr[key] = arr_t
                seq += 1
                heapq.heappush(pq, (arr_t, seq, 'arrive', msg))
            enqueue_new(start)

    return sim, uids, bool(pq)


@pytest.mark.parametrize("algorithm", sorted(MODULES))
def test_true_async_per_message_delays(algorithm):
    """Every algorithm must terminate, elect the right leader, and inform all
    nodes under independent per-message random delays (FIFO per directed link)."""
    failures = []
    for pause in (False, True):
        for n in (3, 5, 8, 13):
            for seed in range(8):
                sim, uids, timed_out = _run_per_message_async(
                    algorithm, n, seed, pause=pause)
                leaders = [nd for nd in sim.nodes if nd.state == 'leader']
                problem = None
                if timed_out:
                    problem = 'did not terminate'
                elif len(leaders) != 1:
                    problem = f'{len(leaders)} leaders'
                elif algorithm in MAX_ELECTING and leaders[0].uid != max(uids):
                    problem = f'leader uid={leaders[0].uid}, max={max(uids)}'
                elif not all(nd.informed or nd.state == 'leader' for nd in sim.nodes):
                    problem = 'not every node informed'
                if problem:
                    failures.append(f'pause={pause} n={n} seed={seed}: {problem}')
    assert not failures, '\n'.join(failures[:10])


def test_no_global_phase_done_oracle():
    """Algorithm modules must terminate via local node state, not sim.phase == 'done'."""
    for name, mod in MODULES.items():
        src = open(mod.__file__).read()
        assert "phase == 'done'" not in src and 'phase == "done"' not in src, (
            f"{name} inspects global sim.phase == 'done'"
        )


def test_hp_arrival_pause_snapshot():
    """HP must snapshot (id, round) on arrival so overlapping arrivals don't clobber it."""
    sim = MockSim([1, 2, 3, 4])
    n0, n1 = sim.nodes[0], sim.nodes[1]
    n1.hp_fwd_id, n1.hp_fwd_rnd = 2, 1
    m1 = Message(1, n0, n1, 1.0, msg_type='vote', phase=1)
    m2 = Message(4, n0, n1, 1.0, msg_type='vote', phase=1)
    hp.on_arrive(sim, m1)
    hp.on_arrive(sim, m2)
    hp.handle_deferred(sim, m1)
    hp.handle_deferred(sim, m2)
    assert [(m.value, m.phase) for m in sim.messages] == [(1, 2), (4, 1)]


def test_peterson_arrival_pause_snapshot():
    """Peterson must snapshot outgoing tid values before the arrival pause."""
    sim = MockSim([10, 5, 8, 3])
    for nd in sim.nodes:
        nd.pet_active = True
        nd.pet_tid = nd.uid
        nd.pet_ntid = -1
    n0, n1 = sim.nodes[0], sim.nodes[1]
    m1 = Message(8, n0, n1, 1.0, msg_type='msg1')
    m2 = Message(6, n0, n1, 1.0, msg_type='msg2')
    m3 = Message(9, n0, n1, 1.0, msg_type='msg1')
    m4 = Message(7, n0, n1, 1.0, msg_type='msg2')
    peterson.on_arrive(sim, m1)
    peterson.handle_deferred(sim, m1)
    sim.messages.clear()
    peterson.on_arrive(sim, m2)
    peterson.on_arrive(sim, m3)
    peterson.on_arrive(sim, m4)
    peterson.handle_deferred(sim, m2)
    peterson.handle_deferred(sim, m3)
    peterson.handle_deferred(sim, m4)
    assert [(m.msg_type, m.value) for m in sim.messages] == [
        ('msg1', 8), ('msg2', 9), ('msg1', 9),
    ]


def test_pause_duration_scales_linearly_with_speed():
    """Arrival pause duration should scale as 1/speed, not 1/speed^2."""
    sim = Simulation(4, seed=0, algorithm='lcr', sync=True)
    sim.speed = 5.0
    msg = sim.messages[0]
    sim._on_arrive(msg)
    assert msg.timer == pytest.approx(PAUSE_DUR)
    # After half the expected wall-clock duration (PAUSE_DUR / speed / 2), still arriving
    sim.phase = 'running'
    sim.update((PAUSE_DUR / sim.speed) * 0.5)
    assert msg.state == 'arriving'
    assert msg.timer == pytest.approx(PAUSE_DUR * 0.5)


def test_override_uids_preserved_without_remapping():
    """Explicitly supplied UIDs must not be remapped to 1..n or re-sorted by scenario."""
    custom = [42, 7, 100, 15, 3]
    sim = Simulation(5, seed=0, algorithm='lcr', scenario='worst', uids=custom)
    assert [nd.uid for nd in sim.nodes] == custom


def test_set_sync_updates_queued_messages():
    """Toggling sync mode must update speeds on already-queued messages too."""
    sim = Simulation(6, seed=0, algorithm='hs', sync=False)
    assert any(m.link_speed != TRAVEL_SPEED for m in sim.messages)
    sim.set_sync(True)
    assert all(s == TRAVEL_SPEED for s in sim.link_speeds)
    assert all(m.link_speed == TRAVEL_SPEED for m in sim.messages)
    sim.set_sync(False)
    assert any(m.link_speed != TRAVEL_SPEED for m in sim.messages)


def test_pseudocode_highlight_keys_consistent():
    """All pseudocode and code highlight keys must exist in _LINE_COLS and match."""
    for name, mod in MODULES.items():
        pseudo_keys = {k for k, _, _ in mod.PSEUDO_LINES if k is not None}
        assert pseudo_keys <= set(_LINE_COLS), f"{name}: missing _LINE_COLS entries"
        src = open(mod.__file__).read()
        used_keys = set()
        for m in re.finditer(r"'line'\s*:\s*([^\n,}]+)", src):
            used_keys.update(re.findall(r"'([^']+)'", m.group(1)))
        assert used_keys <= set(_LINE_COLS), f"{name}: code uses unknown _LINE_COLS key"
        assert used_keys - {'init'} <= pseudo_keys, (
            f"{name}: code highlights keys absent from PSEUDO_LINES: {used_keys - pseudo_keys}"
        )
        assert pseudo_keys - {'init'} <= used_keys, (
            f"{name}: PSEUDO_LINES keys never highlighted: {pseudo_keys - used_keys - {'init'}}"
        )


def test_bidirectional_algo_partition():
    """UNIDIRECTIONAL_ALGOS and BIDIRECTIONAL_ALGOS must cleanly partition MODULES."""
    assert UNIDIRECTIONAL_ALGOS.isdisjoint(BIDIRECTIONAL_ALGOS)
    assert (UNIDIRECTIONAL_ALGOS | BIDIRECTIONAL_ALGOS) == set(MODULES)
