"""Bodlaender-van Leeuwen Algorithm D (1985) – Deterministic bidirectional ring election.

Stage 1* (initialization, 2n messages total):
  Every node P_i broadcasts its identity to BOTH immediate neighbours.
  After receiving both neighbours' identities, P_i decides:
    - Peak (local maximum): id > left_id AND id > right_id
        → send probe ⟨id⟩ toward the SMALLER neighbour.
    - Non-peak: become a passive relay immediately.

  Deviation from the paper: Stage 1* sets MAX_i := max(left, id, right).
  Taken literally, a peak's probe would then equal MAX at its smaller
  neighbour and trigger the "v = MAX → won" rule there, so MAX_i starts at
  the node's own id instead.  This preserves correctness (the global maximum
  always wins), though a defeated probe may travel one extra hop before
  hitting the larger neighbour itself.

Stage 2* (election):
  All nodes (peaks and non-peaks alike) apply the same MAX rule to arriving
  probes:
    v > MAX : update MAX, relay probe in the same direction
    v = MAX : LEADER (the node's own probe completed the circuit)
    v < MAX : discard silently
  Non-peaks never sent an initial probe, so they can never become leader.

Stage 3 (inauguration):
  Leader sends (!) clockwise around the ring; each node relays once then stops.

Reference: H. L. Bodlaender & J. van Leeuwen, "New upperbounds for
decentralized extrema-finding in a ring of processors", Proc. FCT 1985,
LNCS 199, pp. 119-129.  Algorithm-D.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,          0, "Stage 1* (init):"),
    ('init',        1, "send(id, CW+CCW)"),
    ('ld_discover', 1, "wait for both neighbours"),
    ('ld_peak',     1, "if id > both: peak"),
    ('ld_peak',     2, "  send(id) toward min(L,R)"),
    ('ld_nonpeak',  1, "else: passive"),
    (None,          0, ""),
    (None,          0, "Stage 2* (on probe(v)):"),
    ('ld_relay',    1, "if v > MAX: MAX=v; relay"),
    ('ld_leader',   1, "elif v == MAX: LEADER"),
    ('ld_discard',  1, "else: discard"),
    (None,          0, ""),
    (None,          0, "on (!):"),
    ('ld_inform',   1, "relay (!) onward; stop"),
]


def _send(sim, value, from_node, direction, msg_type='probe'):
    if direction == 'cw':
        dst_idx  = (from_node.idx + 1) % sim.n
        link_idx = from_node.idx
    else:
        dst_idx  = (from_node.idx - 1 + sim.n) % sim.n
        link_idx = dst_idx
    dst = sim.nodes[dst_idx]
    msg = Message(value, from_node, dst, sim.link_speeds[link_idx],
                  direction=direction, msg_type=msg_type)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def init_messages(sim):
    for node in sim.nodes:
        node.ld_max      = node.uid
        node.ld_left_id  = None   # ID of CCW neighbour (arrives via CW discover)
        node.ld_right_id = None   # ID of CW  neighbour (arrives via CCW discover)
        # Stage 1*: broadcast own ID to both immediate neighbours
        _send(sim, node.uid, node, 'cw',  'discover')
        _send(sim, node.uid, node, 'ccw', 'discover')


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.state == 'leader' or node.informed:
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        sim.highlight = {'line': 'ld_inform', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'ld_relay_inform'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if msg.msg_type == 'discover':
        _handle_discover(sim, msg, node)
        return

    # Probe message (Stage 2*)
    _handle_probe(sim, msg, node)


def _handle_discover(sim, msg, node):
    """Stage 1*: buffer incoming neighbour ID; decide on second arrival."""
    # A CW-traveling discover came from the CCW (left) neighbour
    if msg.direction == 'cw':
        node.ld_left_id  = msg.value
    else:
        node.ld_right_id = msg.value

    if node.ld_left_id is None or node.ld_right_id is None:
        msg.deferred = 'discard'   # still waiting for the other direction
        return

    # Both neighbours known — trigger peak decision after pause
    node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
    sim.highlight = {'line': 'ld_discover', 'node': node, 'timer': PAUSE_DUR}
    msg.deferred  = 'ld_decide_peak'


def _handle_probe(sim, msg, node):
    """Stage 2*: every node applies the same MAX comparison."""
    v = msg.value

    if v > node.ld_max:
        node.ld_max    = v
        node.dominated = True
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight  = {'line': 'ld_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred   = 'ld_relay'

    elif v == node.ld_max:
        # Own probe completed the full circuit — LEADER
        node.state    = 'leader'
        node.informed = True
        sim.leader    = node
        sim.phase     = 'done'
        node.trigger_flash(C_NODE_LEADER, 1.5)
        sim.highlight = {'line': 'ld_leader', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'ld_announce'   # fires after the arrival pause

    else:
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'ld_discard', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'ld_relay_inform':
        _send(sim, msg.value, node, msg.direction, 'inform')
        sim.stats['forwards'] += 1
        return

    if msg.deferred == 'ld_announce':
        _send(sim, node.uid, node, 'cw', 'inform')
        sim.stats['forwards'] += 1
        msg.state = 'leader'
        msg.timer = 1.5
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'ld_decide_peak':
        _exec_decide_peak(sim, node)
        return

    if msg.deferred == 'ld_relay':
        _send(sim, msg.value, node, msg.direction, 'probe')
        sim.stats['forwards'] += 1


def _exec_decide_peak(sim, node):
    """After both neighbours are known, decide if peak and send probe."""
    left_id  = node.ld_left_id    # CCW neighbour
    right_id = node.ld_right_id   # CW  neighbour

    if node.uid > left_id and node.uid > right_id:
        # Peak: send probe toward the smaller neighbour
        direction = 'ccw' if left_id < right_id else 'cw'
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'ld_peak', 'node': node, 'timer': PAUSE_DUR}
        _send(sim, node.uid, node, direction, 'probe')
        sim.stats['forwards'] += 1
    else:
        # Non-peak: passivate immediately
        node.dominated = True
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'ld_nonpeak', 'node': node, 'timer': PAUSE_DUR}
