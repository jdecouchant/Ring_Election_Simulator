"""Peterson (1982) unidirectional ring election — the basic algorithm.

  G. L. Peterson, "An O(n log n) unidirectional algorithm for the circular
  extrema problem", ACM TOPLAS 4(4), 1982, §2.

Every process starts active with tid := its initial value (uid).

Active process, each phase:
  send msg1(tid);         receive msg1(ntid)
  send msg2(max(tid, ntid)); receive msg2(nntid)
  if ntid >= max(tid, nntid): tid := ntid   (left neighbour is a local max)
  else:                       become relay
Sending max(tid, ntid) rather than ntid handles the case of two active
processes ("an active process will never send a tid lower than its own").

Relay processes pass every message on unchanged.

Termination: any process (active or relay) that receives its own *initial*
value announces itself elected.  Hence the leader is the process holding the
maximum uid, not the active process that ends up representing it.

At most 2n⌊log n⌋ + n messages before the announcement.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,          0, "on start:"),
    ('init',        1, "tid=id; send msg1(tid)"),
    (None,          0, ""),
    (None,          0, "on msg1(v) / msg2(v):"),
    ('pet_leader',  1, "if v==initial id: LEADER"),
    (None,          0, ""),
    (None,          0, "on msg1(v) [active]:"),
    ('pet_near',    1, "ntid=v; send msg2(max(tid,v))"),
    (None,          0, ""),
    (None,          0, "on msg2(v) [active]:"),
    ('pet_survive', 1, "if ntid >= max(tid,v):"),
    ('pet_survive', 2, "  tid=ntid; send msg1(tid)"),
    ('pet_passive', 1, "else: become relay"),
    (None,          0, ""),
    ('pet_relay',   0, "[relay]: pass message on"),
]


def _send(sim, value, from_node, msg_type):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    msg = Message(value, from_node, dst, sim.link_speeds[from_node.idx], msg_type=msg_type)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def _send_inform(sim, from_node, value):
    nxt = sim.nodes[(from_node.idx + 1) % sim.n]
    sim.messages.append(Message(value, from_node, nxt, sim.link_speeds[from_node.idx],
                                msg_type='inform'))
    sim.stats['created'] += 1


def init_messages(sim):
    for node in sim.nodes:
        node.pet_active = True
        node.pet_tid    = node.uid   # temporary identifier; node.uid stays the initial value
        node.pet_ntid   = -1         # tid of the nearest active left neighbour
        _send(sim, node.pet_tid, node, 'msg1')


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'pet_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if msg.msg_type not in ('msg1', 'msg2'):
        msg.deferred = 'discard'
        return

    if msg.value == node.uid:
        # Own initial value came round: it is the maximum, so this node wins
        # (whether it is still active or already a relay).
        node.informed = True
        _send_inform(sim, node, msg.value)
        msg.deferred = 'leader'
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'pet_leader', 'node': node, 'timer': PAUSE_DUR}
    elif not node.pet_active:
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'pet_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'pet_relay_msg'
    elif msg.msg_type == 'msg1':
        _handle_msg1(sim, msg, node)
    else:
        _handle_msg2(sim, msg, node)


def _handle_msg1(sim, msg, node):
    node.pet_ntid = msg.value
    msg.pet_out   = max(node.pet_tid, msg.value)   # snapshot before pause
    node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
    sim.highlight = {'line': 'pet_near', 'node': node, 'timer': PAUSE_DUR}
    msg.deferred = 'pet_to_msg2'


def _handle_msg2(sim, msg, node):
    nntid = msg.value
    ntid  = node.pet_ntid
    if ntid >= max(node.pet_tid, nntid):
        # Left active neighbour holds a local maximum — adopt it
        node.pet_tid = ntid
        msg.pet_out  = ntid                        # snapshot before pause
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'pet_survive', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'pet_new_msg1'
    else:
        # Become a relay; the msg2 has been received (consumed) here
        node.pet_active = False
        node.dominated  = True
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'pet_passive', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'pet_inform_relay':
        nxt = sim.nodes[(node.idx + 1) % sim.n]
        sim.messages.append(Message(msg.value, node, nxt, sim.link_speeds[node.idx],
                                    msg_type='inform'))
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'pet_to_msg2':
        _send(sim, msg.pet_out, node, 'msg2')
        sim.stats['forwards'] += 1

    elif msg.deferred == 'pet_new_msg1':
        _send(sim, msg.pet_out, node, 'msg1')
        sim.stats['forwards'] += 1

    elif msg.deferred == 'pet_relay_msg':
        _send(sim, msg.value, node, msg.msg_type)
        sim.stats['forwards'] += 1
