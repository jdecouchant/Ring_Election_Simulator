"""Rotem-Korach-Santoro (1981) randomized bidirectional ring election.

  E. Korach, D. Rotem & N. Santoro, "A probabilistic algorithm for
  decentralized extrema-finding in a circular configuration of processors",
  Technical Report CS-81-19, University of Waterloo, 1981.

Each initiator sends PROBE(id) in a randomly chosen direction (CW or CCW).

On receiving PROBE(v):
  v == own id      → LEADER; send INFORM CW.
  v > curMaxSeen   → update curMaxSeen; relay in same direction.
  v < curMaxSeen   → discard.

All nodes participate. INFORM travels CW until it wraps back to the leader.
Expected O(n log n) messages (randomized).
"""

import random
from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,       0, "on start:"),
    ('init',     1, "  send probe(id) rand dir"),
    (None,       0, ""),
    (None,       0, "on probe(v):"),
    ('rks_lead', 1, "  if v == id: LEADER"),
    ('rks_fwd',  1, "  elif v > maxSeen: relay"),
    ('rks_disc', 1, "  else: discard"),
]


def _send_cw(sim, value, from_node, msg_type='probe'):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    sim.messages.append(Message(value, from_node, dst, sim.link_speeds[from_node.idx],
                                direction='cw', msg_type=msg_type))
    sim.stats['created'] += 1


def _send_ccw(sim, value, from_node, msg_type='probe'):
    pred_idx = (from_node.idx - 1) % sim.n
    dst      = sim.nodes[pred_idx]
    sim.messages.append(Message(value, from_node, dst, sim.link_speeds[pred_idx],
                                direction='ccw', msg_type=msg_type))
    sim.stats['created'] += 1


def init_messages(sim):
    rng = random.Random(sim.seed)
    for node in sim.nodes:
        node.rks_cur_max = node.uid
        if sim.scenario == 'worst':
            # Worst case: all probes travel in the same direction → degenerates to
            # unidirectional Chang-Roberts; combined with descending IDs this achieves O(n²).
            _send_cw(sim, node.uid, node)
        elif sim.scenario == 'best':
            # Best case: ascending IDs + all CW → each non-max probe dies after 1 hop
            # (next CW neighbor has a larger ID); max probe circles the full ring.
            # Total: (n−1) + n + n = 3n−1 messages.
            _send_cw(sim, node.uid, node)
        elif rng.randint(0, 1):
            _send_cw(sim, node.uid, node)
        else:
            _send_ccw(sim, node.uid, node)


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'rks_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    v = msg.value

    if v == node.uid:
        node.informed = True
        _send_cw(sim, v, node, 'inform')
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'rks_lead', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'leader'
    elif v > node.rks_cur_max:
        node.rks_cur_max = v
        node.dominated   = True
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'rks_fwd', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'rks_relay'
    else:
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'rks_disc', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst
    if msg.deferred == 'rks_inform_relay':
        _send_cw(sim, msg.value, node, 'inform')
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'rks_relay':
        if msg.direction == 'cw':
            _send_cw(sim, msg.value, node)
        else:
            _send_ccw(sim, msg.value, node)
        sim.stats['forwards'] += 1
