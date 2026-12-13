"""Dolev-Klawe-Rodeh (1982) unidirectional ring election — Algorithm B.

  D. Dolev, M. Klawe & M. Rodeh, "An O(n log n) unidirectional distributed
  algorithm for extrema finding in a circle", J. Algorithms 3, 1982, §3.2.
  At most 1.5 n log n + O(n) messages.

Every process v has phase(v) (initially 0), max(v) (initially its id) and a
state: active, waiting or passive.  All processes start active.

Messages: M1 = (1, i, p, c) with a hop counter c, and M2 = (2, j).

B1  Active v initiates M1 (1, max(v), phase(v), 2^phase(v)).
    On M1 (1, i, p, c):
      i > max(v) → max(v) := i; waiting          (no M2 sent)
      otherwise  → passive; send M2 (2, max(v))

B2  Waiting v:
      M2 arrives → phase(v) += 1; active; perform B1
      M1 arrives → passive, then handle it as in B3.1

B3  Passive v:
      M1 (1, i, p, c):
        if i >= max(v) and c >= 1:
          max(v) := i
          c > 1  → send (1, i, p, c-1)
          c == 1 → waiting; phase(v) := p; send (1, i, p, 0)
        else     → send (1, i, p, 0)
      M2 (2, j):  j < max(v) → drop (j cannot be the global maximum)
                  otherwise  → pass it on

Termination: any process receiving a message carrying its own id knows its
id is the global maximum; it becomes leader and sends an inform wave.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,          0, "on start:"),
    ('init',        1, "  send M1(max, phase, 2^phase)"),
    (None,          0, ""),
    ('dkr_leader',  0, "any msg carrying own id: LEADER"),
    (None,          0, ""),
    (None,          0, "active, on M1(i):"),
    ('dkr_adv',     1, "  i>max: max=i; waiting"),
    ('dkr_short',   1, "  else: passive; send M2(max)"),
    (None,          0, ""),
    (None,          0, "waiting:"),
    ('dkr_survive', 1, "  on M2: phase++; active"),
    ('dkr_pass',    1, "  on M1: passive, then as passive"),
    (None,          0, ""),
    (None,          0, "passive, on M1(i,p,c):"),
    ('dkr_relay',   1, "  i>=max, c>1: max=i; send c-1"),
    ('dkr_lazy',    1, "  i>=max, c==1: max=i; waiting"),
    ('dkr_lazy',    2, "    phase=p; send c=0"),
    ('dkr_relay',   1, "  else: send c=0"),
    (None,          0, "passive, on M2(j):"),
    ('dkr_lazy_d',  1, "  j<max: drop"),
    ('dkr_relay',   1, "  else: pass on"),
]


def _send(sim, value, from_node, msg_type, phase=0, counter=0):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    msg = Message(value, from_node, dst, sim.link_speeds[from_node.idx],
                  msg_type=msg_type, phase=phase, hops_remaining=counter)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def _initiate(sim, node):
    """B1: an active process starts a phase."""
    _send(sim, node.dkr_max, node, 'msg1', node.dkr_phase, 2 ** node.dkr_phase)


def init_messages(sim):
    for node in sim.nodes:
        node.dkr_state = 'active'
        node.dkr_phase = 0
        node.dkr_max   = node.uid
        _initiate(sim, node)


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'dkr_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if msg.value == node.uid:
        # Own id came back: it is the global maximum
        node.informed = True
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'dkr_leader', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'leader'
        _send(sim, node.uid, node, 'inform')
        return

    if msg.msg_type == 'msg1':
        _handle_msg1(sim, msg, node)
    elif msg.msg_type == 'msg2':
        _handle_msg2(sim, msg, node)
    else:
        msg.deferred = 'discard'


def _handle_msg1(sim, msg, node):
    i = msg.value

    if node.dkr_state == 'active':
        if i > node.dkr_max:
            # B1: the left neighbour's value beats ours — wait for its M2
            node.dkr_max   = i
            node.dkr_state = 'waiting'
            node.dominated = True
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'dkr_adv', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'discard'
        else:
            # B1: we beat the left neighbour — tell the right one with M2(max)
            node.dkr_state = 'passive'
            node.dominated = True
            msg.dkr_out    = node.dkr_max   # snapshot: max(v) may change during the pause
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
            sim.highlight = {'line': 'dkr_short', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'dkr_send_msg2'
        return

    if node.dkr_state == 'waiting':
        # B2.2: two M1s in a row — the value we were waiting to adopt lost
        node.dkr_state = 'passive'
        sim.highlight = {'line': 'dkr_pass', 'node': node, 'timer': PAUSE_DUR}

    # B3.1 (passive)
    c = msg.hops_remaining
    if i >= node.dkr_max and c >= 1:
        node.dkr_max = i
        if c > 1:
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'dkr_relay', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'dkr_relay_dec'
        else:
            # Counter ran out here: this process may represent i next phase
            node.dkr_state = 'waiting'
            node.dkr_phase = msg.phase
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'dkr_lazy', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'dkr_relay_zero'
    else:
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'dkr_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'dkr_relay_zero'


def _handle_msg2(sim, msg, node):
    j = msg.value

    if node.dkr_state == 'waiting':
        # B2.1: confirmation — j == max(v); start the next phase
        node.dkr_phase += 1
        node.dkr_state  = 'active'
        node.dominated  = False
        msg.dkr_out     = (node.dkr_max, node.dkr_phase)
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'dkr_survive', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'dkr_initiate'

    elif node.dkr_state == 'passive' and j >= node.dkr_max:
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'dkr_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'dkr_relay_msg2'

    else:
        # Passive with j < max(v): j cannot win, the waiting process downstream
        # will become passive on its next M1.  (Active processes never get M2.)
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'dkr_lazy_d', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'dkr_inform_relay':
        _send(sim, msg.value, node, 'inform')
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'dkr_send_msg2':
        _send(sim, msg.dkr_out, node, 'msg2')
        sim.stats['forwards'] += 1

    elif msg.deferred == 'dkr_initiate':
        value, phase = msg.dkr_out
        _send(sim, value, node, 'msg1', phase, 2 ** phase)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'dkr_relay_dec':
        _send(sim, msg.value, node, 'msg1', msg.phase, msg.hops_remaining - 1)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'dkr_relay_zero':
        _send(sim, msg.value, node, 'msg1', msg.phase, 0)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'dkr_relay_msg2':
        _send(sim, msg.value, node, 'msg2')
        sim.stats['forwards'] += 1
