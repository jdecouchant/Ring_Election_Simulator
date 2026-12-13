"""Alternate election algorithm (bidirectional ring).

A variant of Chang-Roberts in which candidates alternate the direction of
their messages from one stage to the next.  Based on:
  E. Chang & R. Roberts, "An improved algorithm for decentralized
  extrema-finding in circular configurations of processes",
  Communications of the ACM 22(5), 1979, pp. 281-283.

Each active node starts by sending VOTE(id) clockwise (round 0).

On receiving VOTE(v) at an active node:
  v == id  → LEADER; send INFORM clockwise.
  v > id   → become passive (dominated).
  v < id   → survive; round++; re-send id clockwise (round even) or
              counterclockwise (round odd).

Each VOTE carries the sender's round.  An active node in round r handles
only round-r votes: a vote from round r+1 (sent by a neighbour that has
already finished round r) can overtake the round-r vote coming from the
other side, so it is held until the node reaches that round — or relayed if
the node goes passive first.  This keeps every candidate comparing against
the neighbour it is paired with in that stage.

Passive nodes relay VOTE in the message's original direction.
INFORM travels clockwise until it returns to the leader node (already
informed → discard), notifying all nodes along the way.

Because non-initiator nodes never activate, all nodes must initiate so
that the global-maximum ID eventually enters the ring.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,           0, "on start:"),
    ('init',         1, "  send vote(id) →"),
    (None,           0, ""),
    (None,           0, "on vote(v):"),
    ('alt_leader',   1, "  if active & v==id: LEADER"),
    ('alt_passive',  1, "  elif active & v>id: passive"),
    ('alt_cross',    2, "    if crossed: inform CW+CCW"),
    ('alt_survive',  1, "  elif active & v<id:"),
    ('alt_survive',  2, "    round++"),
    ('alt_survive',  2, "    even round→ cw, odd→ ccw"),
    ('alt_relay',    1, "  else: relay same dir"),
    ('alt_cross',    2, "    if crossed: inform CW+CCW"),
]


def _send_cw(sim, value, from_node, msg_type, rnd=0):
    dst = sim.nodes[(from_node.idx + 1) % sim.n]
    msg = Message(value, from_node, dst, sim.link_speeds[from_node.idx],
                  direction='cw', msg_type=msg_type, phase=rnd)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def _send_ccw(sim, value, from_node, msg_type, rnd=0):
    pred_idx = (from_node.idx - 1) % sim.n
    dst      = sim.nodes[pred_idx]
    spd      = sim.link_speeds[pred_idx]   # speed of the link between pred and from_node
    msg = Message(value, from_node, dst, spd,
                  direction='ccw', msg_type=msg_type, phase=rnd)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def init_messages(sim):
    for node in sim.nodes:
        node.alt_active = True
        node.alt_round  = 0
        node.alt_held   = []    # (value, direction, round) votes from a future round
        _send_cw(sim, node.uid, node, 'vote', 0)


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        if node.state == 'leader' or node.informed:
            msg.deferred = 'discard'
            return
        if node.alt_active and msg.value == node.uid:
            # Own inform arrived back — this node is the leader
            node.informed = True
            node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
            sim.highlight = {'line': 'alt_leader', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred = 'leader'
            return
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        msg.deferred = 'alt_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if msg.msg_type == 'vote':
        _handle_vote(sim, msg, node)
    else:
        msg.deferred = 'discard'


def _check_cross(sim, msg, node, vote):
    """Update per-direction max; send inform in both directions on crossing."""
    if msg.direction == 'cw':
        node.max_seen_cw  = max(node.max_seen_cw,  vote)
    else:
        node.max_seen_ccw = max(node.max_seen_ccw, vote)
    if node.max_seen_cw == node.max_seen_ccw == vote and not node.informed:
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        sim.highlight = {'line': 'alt_cross', 'node': node, 'timer': PAUSE_DUR}
        _send_cw(sim,  vote, node, 'inform')
        _send_ccw(sim, vote, node, 'inform')
        return True
    return False


def _handle_vote(sim, msg, node):
    vote = msg.value

    if node.alt_active and msg.phase > node.alt_round and vote != node.uid:
        # Vote from a later round overtook ours: keep it for that round
        node.alt_held.append((vote, msg.direction, msg.phase))
        msg.deferred = 'discard'
        return

    if node.alt_active:
        if vote == node.uid:
            # Own probe completed a full circuit — this node is the leader
            node.informed = True
            _send_cw(sim, vote, node, 'inform')
            node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
            sim.highlight = {'line': 'alt_leader', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'leader'
        elif vote > node.uid:
            # Dominated — become passive; detect crossing
            node.alt_active = False
            node.dominated  = True
            if not _check_cross(sim, msg, node, vote):
                node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
                sim.highlight = {'line': 'alt_passive', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'alt_release_held'
        else:
            # Survive — re-send id in alternating direction
            node.alt_round += 1
            msg.alt_send_round = node.alt_round   # another vote may advance the round during the pause
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'alt_survive', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'alt_resend'
    else:
        # Passive: relay in original direction; detect crossing
        crossed = _check_cross(sim, msg, node, vote)
        if not crossed:
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'alt_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'discard' if crossed else 'alt_relay_vote'


class _Held:
    """A held vote re-injected through the normal arrival handler."""
    def __init__(self, value, direction, rnd, dst):
        self.value, self.direction, self.phase, self.dst = value, direction, rnd, dst
        self.msg_type = 'vote'
        self.deferred = None


def _replay_held(sim, node):
    """After a round change (or going passive), process held votes that are
    now current; passive nodes relay all of them."""
    held, node.alt_held = node.alt_held, []
    for value, direction, rnd in held:
        if node.alt_active and rnd > node.alt_round:
            node.alt_held.append((value, direction, rnd))
            continue
        hm = _Held(value, direction, rnd, node)
        on_arrive(sim, hm)
        if hm.deferred == 'leader':
            # Cannot happen (own votes are never held); keep the engine contract simple
            continue
        if hm.deferred not in (None, 'discard'):
            handle_deferred(sim, hm)


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'alt_inform_relay':
        if msg.direction == 'cw':
            _send_cw(sim, msg.value, node, 'inform')
        else:
            _send_ccw(sim, msg.value, node, 'inform')
        sim.stats['forwards'] += 1
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'alt_resend':
        rnd = msg.alt_send_round
        if rnd % 2 == 1:
            _send_ccw(sim, node.uid, node, 'vote', rnd)
        else:
            _send_cw(sim, node.uid, node, 'vote', rnd)
        sim.stats['forwards'] += 1
        _replay_held(sim, node)

    elif msg.deferred == 'alt_release_held':
        _replay_held(sim, node)

    elif msg.deferred == 'alt_relay_vote':
        if msg.direction == 'cw':
            _send_cw(sim, msg.value, node, 'vote', msg.phase)
        else:
            _send_ccw(sim, msg.value, node, 'vote', msg.phase)
        sim.stats['forwards'] += 1
