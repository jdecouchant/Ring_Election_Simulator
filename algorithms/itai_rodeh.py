"""Itai-Rodeh (1981) randomised leader election on anonymous unidirectional rings.

  A. Itai & M. Rodeh, "Symmetry breaking in distributed networks",
  Proc. 22nd FOCS (SFCS), 1981, pp. 150-158.
  Journal version: Information and Computation 88(1), 1990, pp. 60-87.

Each node picks a random ID and sends it clockwise with a hop counter and a
duplicate flag.

On receiving (vote v, round r, hops h, dup):
  passive                            → relay (v, r, h+1, dup)
  active, r < round OR (r==round AND v < id)
                                     → discard  (stale / inferior)
  active, r > round OR (r==round AND v > id)
                                     → become passive, relay (v, r, h+1, dup)
  active, r==round AND v==id AND h < n
                                     → relay (v, r, h+1, dup=True)  (collision en route)
  active, r==round AND v==id AND h==n AND dup==True
                                     → collision confirmed: round++, new id, resend
  active, r==round AND v==id AND h==n AND dup==False
                                     → LEADER
"""

import random

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,           0, "on start:"),
    ('init',         1, "id = random(0..R)"),
    ('init',         1, "send(id, round=0, hops=1, dup=F)"),
    (None,           0, ""),
    (None,           0, "on receive(v, r, h, dup):"),
    ('ir_relay',     1, "if passive:"),
    ('ir_relay',     2, "  relay(v, r, h+1, dup)"),
    ('ir_discard',   1, "elif r<round or (r==round,v<id):"),
    ('ir_discard',   2, "  discard"),
    ('ir_pass',      1, "elif r>round or (r==round,v>id):"),
    ('ir_pass',      2, "  passive; relay(v, r, h+1, dup)"),
    ('ir_collision', 1, "elif h<n: {v==id, collision}"),
    ('ir_collision', 2, "  relay(v, r, h+1, dup=True)"),
    ('ir_resend',    1, "elif h==n and dup:"),
    ('ir_resend',    2, "  round++; id=random"),
    ('ir_resend',    2, "  send(id, round, 1, False)"),
    ('leader',       1, "elif h==n and not dup: LEADER"),
]


def _send_inform(sim, from_node, value):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    m = Message(value, from_node, dst, sim.link_speeds[from_node.idx], msg_type='inform')
    sim.messages.append(m)
    sim.stats['created'] += 1


def _send(sim, value, from_node, rnd, hops, duplicate=False):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    m = Message(value, from_node, dst, sim.link_speeds[from_node.idx],
                phase=rnd, hops_remaining=hops)
    m.duplicate = duplicate
    sim.messages.append(m)
    sim.stats['created'] += 1


def init_messages(sim):
    rng = random.Random(sim.seed)
    sim.ir_rng = rng   # reused for re-draws so a seed reproduces the whole run
    for node in sim.nodes:
        node.ir_active = True
        node.ir_round  = 0
        node.uid       = rng.randint(0, sim.ir_id_range)
        node.max_seen  = node.uid
        _send(sim, node.uid, node, 0, 1, duplicate=False)


def on_arrive(sim, msg):
    node = msg.dst
    v   = msg.value
    r   = msg.phase
    h   = msg.hops_remaining
    dup = getattr(msg, 'duplicate', False)

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'ir_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    # Passive: relay unconditionally
    if not node.ir_active:
        msg.deferred = 'ir_relay'
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'ir_relay', 'node': node, 'timer': PAUSE_DUR}
        return

    # Active node — case 1: stale round or inferior id → discard
    if r < node.ir_round or (r == node.ir_round and v < node.uid):
        msg.deferred = 'discard'
        sim.highlight = {'line': 'ir_discard', 'node': node, 'timer': PAUSE_DUR}
        return

    # Active node — case 2: superior round or larger id → become passive, relay
    if r > node.ir_round or (r == node.ir_round and v > node.uid):
        node.ir_active = False
        node.dominated = True
        msg.deferred   = 'ir_pass'
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'ir_pass', 'node': node, 'timer': PAUSE_DUR}
        return

    # r == node.ir_round and v == node.uid from here
    if h < sim.n:
        # Case 3: own vote seen en route — collision, relay with dup=True
        msg.deferred = 'ir_collision_relay'
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'ir_collision', 'node': node, 'timer': PAUSE_DUR}

    elif h == sim.n and dup:
        # Case 4: full circuit, duplicate was set — start next round
        node.ir_round += 1
        node.uid       = sim.ir_rng.randint(0, sim.ir_id_range)
        node.dominated = False
        msg.ir_out     = (node.uid, node.ir_round)   # snapshot before pause
        msg.deferred   = 'ir_next_round'
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'ir_resend', 'node': node, 'timer': PAUSE_DUR}

    elif h == sim.n and not dup:
        # Case 5: full circuit, no duplicate — elected
        node.informed = True
        _send_inform(sim, node, v)
        msg.deferred = 'leader'
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'leader', 'node': node, 'timer': PAUSE_DUR}

    else:
        msg.deferred = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst
    dup  = getattr(msg, 'duplicate', False)

    if msg.deferred == 'ir_inform_relay':
        dst = sim.nodes[(node.idx + 1) % sim.n]
        m = Message(msg.value, node, dst, sim.link_speeds[node.idx], msg_type='inform')
        sim.messages.append(m)
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'ir_relay':
        _send(sim, msg.value, node, msg.phase, msg.hops_remaining + 1, dup)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'ir_pass':
        _send(sim, msg.value, node, msg.phase, msg.hops_remaining + 1, dup)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'ir_collision_relay':
        _send(sim, msg.value, node, msg.phase, msg.hops_remaining + 1, True)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'ir_next_round':
        out_uid, out_rnd = msg.ir_out
        _send(sim, out_uid, node, out_rnd, 1, False)
        sim.stats['forwards'] += 1
        sim.highlight = {'line': 'ir_resend', 'node': node, 'timer': PAUSE_DUR}
