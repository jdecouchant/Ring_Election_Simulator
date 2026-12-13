"""Le Lann (1977) ring election algorithm.

  G. Le Lann, "Distributed systems - towards a formal approach",
  Proc. 7th IFIP Congress, Toronto, 1977, pp. 155-160.
"""

from models import Message
from constants import C_FLASH_FWD, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,      0, "on start:"),
    ('init',    1, "if initiator:"),
    ('init',    2, "send(own_id)"),
    (None,      0, ""),
    (None,      0, "on receive(m):"),
    ('wake',    1, "if not yet woken:"),
    ('wake',    2, "send(own_id)"),
    (None,      1, "max_id = max(max_id, m)"),
    ('passive', 1, "if m != own_id:"),
    ('forward', 2, "send(m)"),
    ('leader',  1, "elif m == own_id:"),
    ('leader',  2, "if max_id == own_id: LEADER"),
    ('done',    2, "else: discard"),
]


def init_messages(sim):
    """Initiator nodes each send their own ID clockwise."""
    for node in sim.nodes:
        if node.is_initiator:
            nxt = sim.nodes[(node.idx + 1) % sim.n]
            sim.messages.append(Message(node.uid, node, nxt, sim.link_speeds[node.idx]))
            sim.stats['created'] += 1


def on_arrive(sim, msg):
    node = msg.dst
    v    = msg.value

    # Non-initiator receiving for the first time: wake up and send own ID first
    if node.max_seen == 0:
        nxt = sim.nodes[(node.idx + 1) % sim.n]
        sim.messages.append(Message(node.uid, node, nxt, sim.link_speeds[node.idx]))
        sim.stats['created'] += 1
        node.max_seen = node.uid
        sim.highlight = {'line': 'wake', 'node': node, 'timer': PAUSE_DUR}

    node.max_seen = max(node.max_seen, v)

    if v != node.uid:
        if v > node.uid:
            node.dominated = True
        msg.deferred = 'forward'
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'passive' if v > node.uid else 'forward',
                         'node': node, 'timer': PAUSE_DUR}

    else:
        # Own message returned after a full trip
        if node.max_seen == node.uid:
            msg.deferred = 'leader'
            node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
            sim.highlight = {'line': 'leader', 'node': node, 'timer': PAUSE_DUR}
        else:
            # max_seen > uid: another node won
            node.dominated = True
            node.informed  = True
            msg.deferred   = 'discard'
            node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
            sim.highlight = {'line': 'done', 'node': node, 'timer': PAUSE_DUR}
