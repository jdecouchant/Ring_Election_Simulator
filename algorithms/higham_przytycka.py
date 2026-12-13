"""Higham-Przytycka ring election algorithm (1996).

  L. Higham & T. Przytycka, "A simple, efficient algorithm for maximum
  finding on rings", Information Processing Letters, 1996.
  Earlier version in Proc. WDAG 1993, LNCS.

Unidirectional (CW) ring. All nodes are initiators.

Each node tracks (fwd_id, fwd_rnd) — the label and round of the last
envelope it sent. Initially fwd_id = own uid, fwd_rnd = 1 (rounds start at 1,
as in the paper's LE.BASIC).

On receiving VOTE(v, r) at a node:
  (v, r) == (fwd_id, fwd_rnd)        → ELECTED; send INFORM.
  NOT casualty                        → maybe promote r; update fwd; relay.
  Casualty                            → discard.

Casualty condition (same round, r == fwd_rnd):
  odd  r: v > fwd_id  (the larger label dies)
  even r: v < fwd_id  (the smaller label dies)
  The alternation is what bounds the algorithm by O(n log n); with a fixed
  comparison an ascending ring costs n² messages.

Promotion: when same round and NOT casualty: increment r before forwarding.

HP elects a leader, not necessarily the maximum: the leader is the node that
passes the Leader-test.  (The paper turns this into maximum finding with 2n
extra messages; that step is not animated.)

In different rounds (r != fwd_rnd), the message is always forwarded as-is
and the node's fwd is updated to (v, r).
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,      0, "on start:"),
    ('init',    1, "  send vote(id, 1)"),
    (None,      0, ""),
    (None,      0, "on vote(v, r):"),
    ('hp_lead', 1, "  if (v,r)==fwd: LEADER"),
    ('hp_fwd',  1, "  elif not casualty:"),
    ('hp_fwd',  2, "    (casualty: r==fwd_r and"),
    ('hp_fwd',  2, "     odd r: v>fwd_v, even r: v<fwd_v)"),
    ('hp_fwd',  2, "    if same round: r\u2191"),
    ('hp_fwd',  2, "    fwd=(v,r); relay"),
    ('hp_disc', 1, "  else: discard"),
]


def _send_inform(sim, from_node):
    nxt = sim.nodes[(from_node.idx + 1) % sim.n]
    sim.messages.append(Message(from_node.uid, from_node, nxt,
                                sim.link_speeds[from_node.idx], msg_type='inform'))
    sim.stats['created'] += 1


def _is_casualty(node, v, r):
    """Casualty-test from LE.BASIC: odd rounds kill the larger label,
    even rounds the smaller."""
    if node.hp_fwd_rnd != r:
        return False
    return v > node.hp_fwd_id if r % 2 == 1 else v < node.hp_fwd_id


def init_messages(sim):
    for node in sim.nodes:
        node.hp_fwd_id  = node.uid
        node.hp_fwd_rnd = 1
        nxt = sim.nodes[(node.idx + 1) % sim.n]
        sim.messages.append(Message(node.uid, node, nxt, sim.link_speeds[node.idx],
                                    msg_type='vote', phase=1))
        sim.stats['created'] += 1


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'hp_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    v, r = msg.value, msg.phase

    if v == node.hp_fwd_id and r == node.hp_fwd_rnd:
        # Own sponsored (id, round) completed a full circuit — elected
        node.informed = True
        _send_inform(sim, node)
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'hp_lead', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'leader'

    elif not _is_casualty(node, v, r):
        # NOT casualty: forward, possibly promoting the round
        if node.hp_fwd_rnd == r:
            r += 1          # same round → promote
        node.hp_fwd_id  = v
        node.hp_fwd_rnd = r
        msg.hp_out      = (v, r)   # snapshot: another arrival may mutate fwd during pause
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'hp_fwd', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'hp_relay'

    else:
        # Casualty: same round, loses the parity-dependent comparison → discard
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'hp_disc', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def handle_deferred(sim, msg):
    node = msg.dst
    if msg.deferred == 'hp_inform_relay':
        nxt = sim.nodes[(node.idx + 1) % sim.n]
        sim.messages.append(Message(msg.value, node, nxt,
                                    sim.link_speeds[node.idx], msg_type='inform'))
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'hp_relay':
        out_id, out_rnd = msg.hp_out
        nxt = sim.nodes[(node.idx + 1) % sim.n]
        sim.messages.append(Message(out_id, node, nxt,
                                    sim.link_speeds[node.idx],
                                    msg_type='vote', phase=out_rnd))
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1
