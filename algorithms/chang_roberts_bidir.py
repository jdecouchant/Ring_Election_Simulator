"""Bidirectional Chang-Roberts ring election.

Based on:
  E. Chang & R. Roberts, "An improved algorithm for decentralized
  extrema-finding in circular configurations of processes",
  Communications of the ACM 22(5), 1979, pp. 281-283.

Not Franklin's algorithm: Franklin (1982) works in synchronised rounds in
which every active node compares itself with its two nearest active
neighbours.  Here there are no rounds — this is Chang-Roberts run in both
directions at once, with O(n²) messages in the worst case.

Each active node sends PROBE(id) in both directions.
When an active node receives a stronger probe it becomes passive and relays
the probe onward (rather than consuming it and sending an OK back).
Passive nodes relay any probe at least as strong as the best they have seen.

Because the strongest probe is never stopped, it encircles the entire ring
and returns to its sender in a single pass.  One reception of its own id
is sufficient for a node to declare itself leader.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,           0, "on start:"),
    ('init',         1, "send probe(id, CW+CCW)"),
    (None,           0, ""),
    (None,           0, "on probe(vote, dir):"),
    ('fr2_leader',   1, "if active & vote==id:"),
    ('fr2_leader',   2, "  LEADER"),
    ('fr2_passive',  1, "elif active & vote>id:"),
    ('fr2_passive',  2, "  become passive"),
    ('fr2_cross',    2, "  if same id both dirs: informed"),
    ('fr2_passive',  2, "  relay(vote, dir)"),
    ('fr2_relay',    1, "elif passive & vote≥curMax:"),
    ('fr2_cross',    2, "  if same id both dirs: informed"),
    ('fr2_relay',    2, "  relay(vote, dir)"),
]


def _send(sim, value, from_node, direction, msg_type):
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
    for node in sim.nodes:
        node.fr2_active     = True
        node.fr2_cur_max_id = node.uid
        _send(sim, node.uid, node, 'cw',  'probe')
        _send(sim, node.uid, node, 'ccw', 'probe')


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'probe':
        _handle_probe(sim, msg, node)
    else:
        msg.deferred = 'discard'


def _check_cross(sim, msg, node, vote):
    """Update per-direction max and self-inform if same id crossed from both sides."""
    if msg.direction == 'cw':
        node.max_seen_cw  = max(node.max_seen_cw,  vote)
    else:
        node.max_seen_ccw = max(node.max_seen_ccw, vote)
    if node.max_seen_cw == node.max_seen_ccw == vote and not node.informed:
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        sim.highlight = {'line': 'fr2_cross', 'node': node, 'timer': PAUSE_DUR}
        return True
    return False


def _handle_probe(sim, msg, node):
    vote = msg.value

    if node.fr2_active:
        if vote == node.uid:
            if node.informed or node.state == 'leader':
                # Opposite-direction probe returned after already elected
                msg.deferred = 'discard'
                return
            # Own probe returned → elected
            node.informed = True
            sim.highlight = {'line': 'fr2_leader', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred  = 'leader'

        elif vote > node.uid:
            # Stronger probe: step down and relay so the probe keeps going
            node.fr2_active     = False
            node.dominated      = True
            node.fr2_cur_max_id = vote
            if not _check_cross(sim, msg, node, vote):
                node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
                sim.highlight = {'line': 'fr2_passive', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred = 'fr2_relay_probe'

        else:
            # Weaker probe: discard
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
            msg.deferred = 'discard'

    else:
        # Passive: relay anything at least as strong as what we have seen
        if vote >= node.fr2_cur_max_id:
            node.fr2_cur_max_id = vote
            if not _check_cross(sim, msg, node, vote):
                node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
                sim.highlight = {'line': 'fr2_relay', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred = 'fr2_relay_probe'
        else:
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
            msg.deferred = 'discard'


def handle_deferred(sim, msg):
    if msg.deferred == 'fr2_relay_probe':
        _send(sim, msg.value, msg.dst, msg.direction, 'probe')
        sim.stats['forwards'] += 1
