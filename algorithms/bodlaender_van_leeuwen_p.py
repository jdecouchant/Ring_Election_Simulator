"""Bodlaender-van Leeuwen Algorithm P (1985) – Probabilistic bidirectional ring election.

This is Bodlaender & van Leeuwen's re-presentation of the Korach-Rotem-Santoro
(1981) probabilistic protocol (same message-passing rules as `rks`), for which
they proved a tighter expected bound of ~0.707 n H_n + O(n) (~0.49 n log₂ n)
messages before deriving their deterministic Algorithm D.

Each node randomly chooses one direction (CW or CCW with prob ½) and sends
its ID as a probe in that direction.  Each probe travels in its fixed direction
and is processed at every node along the way:

  v > MAX : update MAX, relay probe onward
  v = MAX : this node is the LEADER (its own probe completed the circuit)
  v < MAX : discard silently

When two probes arrive simultaneously from opposite directions the smaller is
ignored and only the larger is processed (naturally handled by the sequential
comparison since IDs are unique).

After election the winner sends (!) around the ring (clockwise) to inform
all nodes.

Reference: H. L. Bodlaender & J. van Leeuwen, "New upperbounds for
decentralized extrema-finding in a ring of processors", Proc. FCT 1985,
LNCS 199, pp. 119-129.  Algorithm-P (presenting Korach, Rotem & Santoro, 1981).
"""

import random
from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,         0, "on start:"),
    ('init',       1, "dir = rand{CW, CCW}"),
    ('init',       1, "MAX = id; send(id, dir)"),
    (None,         0, ""),
    (None,         0, "on probe(v):"),
    ('lp_relay',   1, "if v > MAX: MAX=v; relay"),
    ('lp_leader',  1, "elif v == MAX: LEADER"),
    ('lp_discard', 1, "else: discard"),
    (None,         0, ""),
    (None,         0, "on (!):"),
    ('lp_inform',  1, "relay (!) onward; stop"),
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
    rng = random.Random(sim.seed)
    for node in sim.nodes:
        node.lp_max = node.uid
        if sim.scenario in ('best', 'worst'):
            # Best (ascending IDs + all CW): each non-max probe killed after 1 hop → O(n).
            # Worst (descending IDs + all CW): degenerates to unidirectional CR worst case → O(n²).
            direction = 'cw'
        else:
            direction = rng.choice(['cw', 'ccw'])
        _send(sim, node.uid, node, direction, 'probe')


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.state == 'leader' or node.informed:
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        sim.highlight = {'line': 'lp_inform', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'lp_relay_inform'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    v = msg.value

    if v > node.lp_max:
        node.lp_max    = v
        node.dominated = True
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight  = {'line': 'lp_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred   = 'lp_relay'

    elif v == node.lp_max:
        # Own probe completed the full circuit — this node is the LEADER
        node.state    = 'leader'
        node.informed = True
        sim.leader    = node
        sim.phase     = 'done'
        node.trigger_flash(C_NODE_LEADER, 1.5)
        sim.highlight = {'line': 'lp_leader', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'lp_announce'   # fires after the arrival pause

    else:
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'lp_discard', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'lp_relay_inform':
        _send(sim, msg.value, node, msg.direction, 'inform')
        sim.stats['forwards'] += 1
        return

    if msg.deferred == 'lp_announce':
        _send(sim, node.uid, node, 'cw', 'inform')
        sim.stats['forwards'] += 1
        msg.state = 'leader'
        msg.timer = 1.5
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'lp_relay':
        _send(sim, msg.value, node, msg.direction, 'probe')
        sim.stats['forwards'] += 1
