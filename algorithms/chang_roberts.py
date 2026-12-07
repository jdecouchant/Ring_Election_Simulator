"""Chang-Roberts (LCR, 1979) ring election algorithm.

  E. Chang & R. Roberts, "An improved algorithm for decentralized
  extrema-finding in circular configurations of processes",
  Communications of the ACM 22(5), 1979, pp. 281-283.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,       0, "on start:"),
    ('init',     1, "if initiator:"),
    ('init',     2, "send(own_id)"),
    (None,       0, ""),
    (None,       0, "on receive(m):"),
    ('passive',  1, "if not initiator:"),
    ('passive',  2, "send(m)"),
    ('leader',   1, "elif m == own_id:"),
    ('leader',   2, "-> LEADER"),
    ('forward',  1, "elif m > own_id:"),
    ('forward',  2, "send(m)"),
    # ('discard',  1, "else:"),
    # ('discard',  2, "discard(m)"),
]


def _send_inform(sim, from_node, value):
    """Send a CW inform message to notify other nodes of the elected leader."""
    nxt = sim.nodes[(from_node.idx + 1) % sim.n]
    sim.messages.append(Message(value, from_node, nxt, sim.link_speeds[from_node.idx],
                                msg_type='inform'))
    sim.stats['created'] += 1


def init_messages(sim):
    for node in sim.nodes:
        if node.is_initiator:
            nxt = sim.nodes[(node.idx + 1) % sim.n]
            sim.messages.append(Message(node.uid, node, nxt, sim.link_speeds[node.idx]))
            sim.stats['created'] += 1


def on_arrive(sim, msg):
    node = msg.dst
    v    = msg.value

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'cr_inform_relay'
        return

    if not node.is_initiator:
        node.dominated = True
        msg.deferred   = 'forward'
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'passive', 'node': node, 'timer': PAUSE_DUR}
    elif v == node.uid:
        _send_inform(sim, node, v)
        msg.deferred = 'leader'
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'leader', 'node': node, 'timer': PAUSE_DUR}
    elif v > node.uid:
        node.dominated = True
        msg.deferred   = 'forward'
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'forward', 'node': node, 'timer': PAUSE_DUR}
    else:
        msg.deferred = 'discard'
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'discard', 'node': node, 'timer': PAUSE_DUR}


def handle_deferred(sim, msg):
    if msg.deferred == 'cr_inform_relay':
        nxt = sim.nodes[(msg.dst.idx + 1) % sim.n]
        sim.messages.append(Message(msg.value, msg.dst, nxt,
                                    sim.link_speeds[msg.dst.idx],
                                    msg_type='inform'))
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1
