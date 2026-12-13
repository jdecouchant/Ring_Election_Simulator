"""Franklin (1982) bidirectional ring election algorithm.

  W. R. Franklin, "On an improved algorithm for decentralized extrema
  finding in circular configurations of processors",
  Communications of the ACM 25(5), 1982, pp. 336-337.

Each active node sends its ID in both directions every round.
Passive nodes relay unconditionally; a probe stops at the first active node
at the same phase.  Future-phase probes arriving at an active node are
buffered per direction (since adjacent active nodes differ in phase by at
most 1) and injected or relayed once the node advances or becomes passive.

Decision at an active node that has both buffers filled for the current phase:
  - own > both neighbours → survive, start next round
  - own == both           → only active node left → LEADER
  - otherwise             → become passive

The leader then sends an inform message clockwise so every node learns the
result.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,         0, "on start:"),
    ('init',       1, "send(id, CW+CCW)"),
    (None,         0, ""),
    (None,         0, "on receive(m, dir):"),
    ('fr_relay',   1, "if passive: relay(m, dir)"),
    ('fr_cross',   2, "  if same id both dirs: informed"),
    ('fr_buf',     1, "else: buf[dir] = m"),
    ('fr_buf',     1, "  if both received:"),
    ('fr_leader',  2, "  if id == both: LEADER"),
    ('fr_advance', 2, "  elif id > both: new round"),
    ('fr_passive', 2, "  else: become passive"),
    ('fr_cross',   3, "    if same id both dirs: informed"),
    (None,         0, ""),
    ('fr_inform',  0, "on inform: informed; relay"),
]


def _send(sim, value, from_node, direction, phase, msg_type='probe'):
    if direction == 'cw':
        dst_idx  = (from_node.idx + 1) % sim.n
        link_idx = from_node.idx
    else:
        dst_idx  = (from_node.idx - 1 + sim.n) % sim.n
        link_idx = dst_idx
    dst = sim.nodes[dst_idx]
    msg = Message(value, from_node, dst, sim.link_speeds[link_idx],
                  direction=direction, msg_type=msg_type, phase=phase)
    sim.messages.append(msg)
    sim.stats['created'] += 1



def _process_held(sim, node):
    """After a state transition, inject or relay any buffered future-phase probes."""
    for direction in ('cw', 'ccw'):
        held_attr = f'fr_held_{direction}'
        held = getattr(node, held_attr)
        if held is None:
            continue
        value, phase = held

        if not node.fr_active:
            # Node just went passive: relay the probe onward
            setattr(node, held_attr, None)
            _send(sim, value, node, direction, phase)

        elif phase == node.fr_phase:
            # Probe is now for the current phase: inject into the buffer
            setattr(node, held_attr, None)
            buf_attr = f'fr_buf_{direction}'
            if getattr(node, buf_attr) is None:
                setattr(node, buf_attr, value)
        # If phase > node.fr_phase: leave it for the next advance

    # If both buffers are now filled, decide (no message context needed)
    if node.fr_active and node.fr_buf_cw is not None and node.fr_buf_ccw is not None:
        _do_decide(sim, node, None)


def _do_decide(sim, node, msg):
    """Execute a phase-r decision for node once both buffers are filled.
    msg may be None when called from held-probe injection."""
    v_cw  = node.fr_buf_cw
    v_ccw = node.fr_buf_ccw
    if v_cw is None or v_ccw is None:
        return False
    node.fr_buf_cw  = None
    node.fr_buf_ccw = None

    if node.uid == v_cw and node.uid == v_ccw:
        node.state     = 'leader'
        node.informed  = True
        node.fr_halted = True
        sim.leader     = node
        sim.phase      = 'done'
        node.trigger_flash(C_NODE_LEADER, 1.5)
        sim.highlight = {'line': 'fr_leader', 'node': node, 'timer': PAUSE_DUR}
        _send(sim, node.uid, node, 'cw', node.fr_phase, 'inform')
        if msg is not None:
            msg.state = 'leader'
            msg.timer = 1.5
        return True

    elif node.uid > v_cw and node.uid > v_ccw:
        _do_advance(sim, node, msg)

    else:
        node.fr_active = False
        node.dominated = True
        node.max_seen  = max(node.max_seen, v_cw, v_ccw)
        sim.stats['discards'] += 1
        # Crossing: same probe arrived from both sides → that node is the winner
        if v_cw == v_ccw and not node.informed:
            node.informed = True
            node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
            sim.highlight = {'line': 'fr_cross', 'node': node, 'timer': PAUSE_DUR}
        else:
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
            sim.highlight = {'line': 'fr_passive', 'node': node, 'timer': PAUSE_DUR}
        _process_held(sim, node)   # relay any held probes now that we're passive
    return False


def _do_advance(sim, node, msg):
    """Increment phase and send probes to neighbors in both directions."""
    node.fr_phase += 1
    r = node.fr_phase

    _send(sim, node.uid, node, 'cw',  r)
    _send(sim, node.uid, node, 'ccw', r)
    sim.stats['forwards'] += 2

    node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
    sim.highlight = {'line': 'fr_advance', 'node': node, 'timer': PAUSE_DUR}
    _process_held(sim, node)   # inject any held probes now at the new phase


def init_messages(sim):
    for node in sim.nodes:
        node.fr_active   = True
        node.fr_phase    = 0
        node.fr_buf_cw   = None
        node.fr_buf_ccw  = None
        node.fr_held_cw  = None
        node.fr_held_ccw = None
        node.fr_halted   = False
        _send(sim, node.uid, node, 'cw',  0)
        _send(sim, node.uid, node, 'ccw', 0)


def on_arrive(sim, msg):
    node = msg.dst

    if msg.msg_type == 'inform':
        # Stop only at the leader: nodes may already be 'informed' by a crossing
        if node.state == 'leader' or node.fr_halted:
            msg.deferred = 'discard'
            return
        node.informed  = True
        node.fr_halted = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
        sim.highlight = {'line': 'fr_inform', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'fr_inform_relay'
        return

    if node.fr_halted or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if not node.fr_active:
        if msg.direction == 'cw':
            node.max_seen_cw  = max(node.max_seen_cw,  msg.value)
        else:
            node.max_seen_ccw = max(node.max_seen_ccw, msg.value)
        if node.max_seen_cw == node.max_seen_ccw == msg.value and not node.informed:
            node.informed = True
            node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
            sim.highlight = {'line': 'fr_cross', 'node': node, 'timer': PAUSE_DUR}
        else:
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            sim.highlight = {'line': 'fr_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'fr_relay'
        return

    # Stale message from a past round: drop silently
    if msg.phase < node.fr_phase:
        msg.deferred = 'discard'
        return

    # Future-phase probe: buffer it so it isn't lost if we go passive before
    # advancing.  We keep only the closest-phase probe per direction.
    if msg.phase > node.fr_phase:
        held_attr = 'fr_held_cw' if msg.direction == 'cw' else 'fr_held_ccw'
        existing  = getattr(node, held_attr)
        if existing is None or msg.phase < existing[1]:
            setattr(node, held_attr, (msg.value, msg.phase))
        msg.deferred = 'discard'
        return

    # Same phase: consume
    if msg.direction == 'cw':
        if node.fr_buf_cw is not None:     # duplicate for this direction, discard
            msg.deferred = 'discard'
            return
        node.fr_buf_cw = msg.value
    else:
        if node.fr_buf_ccw is not None:
            msg.deferred = 'discard'
            return
        node.fr_buf_ccw = msg.value

    inferior = msg.value < node.uid
    node.pending_struck = inferior
    node.trigger_flash(C_FLASH_DISC if inferior else C_FLASH_FWD, PAUSE_DUR)
    sim.highlight = {'line': 'fr_buf', 'node': node, 'timer': PAUSE_DUR}

    if node.fr_buf_cw is not None and node.fr_buf_ccw is not None:
        msg.deferred = 'fr_decide'
    else:
        msg.deferred = 'discard'   # waiting for the other direction


def handle_deferred(sim, msg):
    if msg.deferred == 'fr_inform_relay':
        _send(sim, msg.value, msg.dst, 'cw', msg.phase, 'inform')
        sim.stats['forwards'] += 1
        return

    if msg.dst.fr_halted or msg.dst.state == 'leader':
        return

    if msg.deferred == 'fr_relay':
        _send(sim, msg.value, msg.dst, msg.direction, msg.phase)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'fr_decide':
        _do_decide(sim, msg.dst, msg)
