"""Hirschberg-Sinclair (HS) bidirectional ring election algorithm.

  D. S. Hirschberg & J. B. Sinclair, "Decentralized extrema-finding in
  circular configurations of processors",
  Communications of the ACM 23(11), 1980, pp. 627-628.

Two message-saving refinements over the 1980 paper, neither of which changes
the winner or the O(n log n) bound:
  - a node that relays a larger probe becomes passive and stops starting new
    phases (in the paper it keeps probing until one of its probes is
    stopped);
  - a passive node drops a probe smaller than the largest probe it has
    already relayed (the paper compares only against the node's own id).
The election ends when some node sees the same probe value from both
directions; it then sends an inform wave both ways.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,         0, "on start:"),
    ('init',       1, "send probe(id,1) CW+CCW"),
    (None,         0, ""),
    (None,         0, "on probe(id, ttl, dir):"),
    ('hs_leader',  1, "if active, id==own:"),
    ('hs_leader',  2, "-> LEADER"),
    ('hs_reject',  1, "elif active, id < own:"),
    ('hs_reject',  2, "send echo(-dir)"),
    ('hs_passive', 1, "elif active, id > own:"),
    ('hs_passive', 2, "become passive"),
    ('hs_relay',   1, "if ttl > 1: relay(ttl-1)"),
    ('hs_relay',   1, "else: send echo(-dir)"),
    (None,         0, ""),
    (None,         0, "on echo(id, dir):"),
    ('hs_advance', 1, "if id == own:"),
    ('hs_advance', 2, "record echo(dir)"),
    ('hs_advance', 2, "if both echoes:"),
    ('hs_advance', 3, "phase++, new probes"),
    (None,         1, "else: relay echo"),
    (None,         0, ""),
    (None,         0, "on probe/inform crossing:"),
    ('hs_inform',  1, "send inform(id) CW+CCW"),
    (None,         0, "on inform(id):"),
    ('hs_inform',  1, "become informed, pass through"),
]


def _update_crossing(node, value, direction):
    """Update per-direction max tracking; return True if node has now seen
    the same maximum value in both directions (election result detected)."""
    if direction == 'cw':
        node.max_seen_cw = max(node.max_seen_cw, value)
    else:
        node.max_seen_ccw = max(node.max_seen_ccw, value)
    return (node.max_seen_cw > 0
            and node.max_seen_cw == node.max_seen_ccw
            and not node.informed)


def _send(sim, value, from_node, direction, msg_type, hops_remaining, phase):
    """Enqueue a new HS message (probe or echo) in the given direction."""
    if direction == 'cw':
        dst_idx  = (from_node.idx + 1) % sim.n
        link_idx = from_node.idx
    else:
        dst_idx  = (from_node.idx - 1 + sim.n) % sim.n
        link_idx = dst_idx
    dst = sim.nodes[dst_idx]
    msg = Message(value, from_node, dst, sim.link_speeds[link_idx],
                  direction=direction, msg_type=msg_type,
                  hops_remaining=hops_remaining, phase=phase)
    sim.messages.append(msg)
    sim.stats['created'] += 1


def init_messages(sim):
    """Each node sends a phase-0 probe in both directions."""
    for node in sim.nodes:
        _send(sim, node.uid, node, 'cw',  'probe', 1, 0)
        _send(sim, node.uid, node, 'ccw', 'probe', 1, 0)


def on_arrive(sim, msg):
    node = msg.dst

    if sim.phase == 'done':
        # Inform messages must keep propagating until they reach the leader;
        # all other message types are dropped once the election is over.
        if msg.msg_type != 'inform':
            msg.deferred = 'discard'
            return

    if msg.msg_type == 'probe':
        if node.informed:
            msg.deferred = 'discard'
            return
        v = msg.value
        if node.hs_active and v == node.uid:
            # Own probe survived the full ring → LEADER
            msg.deferred = 'leader'
            node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
            sim.highlight = {'line': 'hs_leader', 'node': node, 'timer': PAUSE_DUR}
        elif node.hs_active and v < node.uid:
            # Reject: this probe cannot win — drop it
            msg.deferred = 'discard'
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
            sim.highlight = {'line': 'hs_reject', 'node': node, 'timer': PAUSE_DUR}
        else:
            # Relay (passive node, or active node seeing a larger ID)
            if node.hs_active and v > node.uid:
                node.hs_active = False
                node.dominated = True
                node.max_seen  = max(node.max_seen, v)
                node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
                sim.highlight = {'line': 'hs_passive', 'node': node, 'timer': PAUSE_DUR}
            elif v < node.max_seen:
                # A larger probe already passed through; silently drop
                msg.deferred = 'discard'
                node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
                sim.highlight = {'line': 'hs_reject', 'node': node, 'timer': PAUSE_DUR}
                return
            else:
                node.max_seen = max(node.max_seen, v)
                node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
                sim.highlight = {'line': 'hs_relay', 'node': node, 'timer': PAUSE_DUR}

            # Detect election: node has seen the same max value from both directions.
            # On first detection, send inform in both directions; thereafter just relay.
            crossing = _update_crossing(node, v, msg.direction)
            if crossing:
                node.informed = True
                node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
                sim.highlight = {'line': 'hs_inform', 'node': node, 'timer': PAUSE_DUR}

            if crossing:
                msg.deferred = 'hs_relay_inform' if msg.hops_remaining > 1 else 'hs_echo_inform'
            else:
                msg.deferred = 'hs_relay' if (node.informed or msg.hops_remaining > 1) else 'hs_echo'

    elif msg.msg_type == 'inform':
        if msg.value == node.uid:
            # Inform has arrived back at the winner — stop here
            if node.state == 'leader':
                msg.deferred = 'discard'   # already declared via probe return
            else:
                msg.deferred = 'leader'
                node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
                sim.highlight = {'line': 'hs_leader', 'node': node, 'timer': PAUSE_DUR}
        elif not node.informed:
            node.informed = True
            node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
            sim.highlight = {'line': 'hs_inform', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred = 'hs_relay_inform_msg'
        else:
            msg.deferred = 'discard'

    else:  # echo
        if node.informed:
            msg.deferred = 'discard'
            return
        v = msg.value
        if v == node.uid and node.hs_active and msg.phase == node.hs_phase:
            # Echo returned to its originator
            if msg.direction == 'ccw':
                node.hs_echo_cw = True     # CW probe bounced back as CCW echo
            else:
                node.hs_echo_ccw = True    # CCW probe bounced back as CW echo
            if node.hs_echo_cw and node.hs_echo_ccw:
                msg.deferred = 'hs_advance'
                node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
                sim.highlight = {'line': 'hs_advance', 'node': node, 'timer': PAUSE_DUR}
            else:
                msg.deferred = 'discard'   # wait for the other echo
        elif v != node.uid:
            msg.deferred = 'hs_relay_echo'
        else:
            msg.deferred = 'discard'       # stale echo from an old phase


def handle_deferred(sim, msg):
    """Execute HS-specific deferred actions after the arrival pause."""
    if sim.phase == 'done' and msg.deferred != 'hs_relay_inform_msg':
        return

    if msg.deferred == 'hs_relay':
        _send(sim, msg.value, msg.dst, msg.direction,
              'probe', msg.hops_remaining - 1, msg.phase)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'hs_echo':
        echo_dir = 'ccw' if msg.direction == 'cw' else 'cw'
        _send(sim, msg.value, msg.dst, echo_dir, 'echo', 0, msg.phase)
        if msg.msg_type == 'probe' and \
                not (msg.dst.hs_active and msg.value < msg.dst.uid):
            sim.stats['forwards'] += 1
        else:
            sim.stats['discards'] += 1

    elif msg.deferred == 'hs_relay_echo':
        _send(sim, msg.value, msg.dst, msg.direction, 'echo', 0, msg.phase)
        sim.stats['forwards'] += 1

    elif msg.deferred in ('hs_relay_inform', 'hs_echo_inform'):
        # Election is decided: send inform in both directions.
        # Do not forward the probe or send an echo — they are no longer needed.
        _send(sim, msg.value, msg.dst, 'cw',  'inform', 0, msg.phase)
        _send(sim, msg.value, msg.dst, 'ccw', 'inform', 0, msg.phase)

    elif msg.deferred == 'hs_relay_inform_msg':
        # Re-route the existing message to the next node rather than spawning a new one.
        node = msg.dst
        if msg.direction == 'cw':
            next_idx       = (node.idx + 1) % sim.n
            msg.link_speed = sim.link_speeds[node.idx]
        else:
            next_idx       = (node.idx - 1 + sim.n) % sim.n
            msg.link_speed = sim.link_speeds[next_idx]
        msg.src   = node
        msg.dst   = sim.nodes[next_idx]
        msg.prog  = 0.0
        msg.state = 'traveling'
        sim.stats['created']  += 1
        sim.stats['forwards'] += 1

    elif msg.deferred == 'hs_advance':
        node             = msg.dst
        node.hs_phase   += 1
        node.hs_echo_cw  = False
        node.hs_echo_ccw = False
        ttl = 2 ** node.hs_phase
        _send(sim, node.uid, node, 'cw',  'probe', ttl, node.hs_phase)
        _send(sim, node.uid, node, 'ccw', 'probe', ttl, node.hs_phase)
