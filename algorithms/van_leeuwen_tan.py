"""van Leeuwen-Tan (1987) bidirectional ring election — Algorithm E with the
§4 modification for fully asynchronous (full-duplex) links.

  J. van Leeuwen & R. B. Tan, "An improved upperbound for distributed
  election in bidirectional rings of processors",
  Distributed Computing 2, 1987, pp. 149-160.
  Earlier version: Tech. Rep. RUU-CS-85-23, University of Utrecht, 1985.
  The same 1.44 N log N bound was obtained independently by S. Moran,
  M. Shalom & S. Zaks, Tech. Rep. 389, Technion, 1985.

Uses at most 1.44 * N log N + O(N) messages in the worst case.

Each processor maintains:
  ID   – identifier of a "large" candidate still in the game
  DIR  – direction toward the smaller side (where to probe)
  PNUM – phase number of the most recent phase participated in

Initialization (phase 0):
  Every node sends <uid, 0> in both directions and waits for both
  neighbours' replies.  Nodes that are local minima (both neighbours
  are larger) become active; all others become observant.  Election
  messages that arrive before both phase-0 messages are queued until the
  initialization step is complete.

Active state (with value ID and phase p):
  PNUM := p + 1
  send <ID, PNUM, q=1> in direction DIR
  goto observant

Observant on receiving <v, p, q>:
  p < PNUM              → discard (stale)
  p > PNUM              → relay: PNUM=p, ID=v, DIR=going; send <ID,p,q=0>
  p == PNUM:
    v == ID             → inaugurate
    bypass (§4)         → the message came in over the link on which this
                          node sent its own phase-p message, i.e. the two
                          messages crossed inside the link:
                            node was active in p    → discard
                            node relayed, q == 1    → act as a collision:
                                                      ID=max, DIR→min; active
    v  < ID             → DIR = toward sender; goto active (chase the larger)
    v  > ID             → stop probe; stay observant

Inauguration: the leader is the processor whose uid is the inaugurated ID
(the id held in every ID register, as assumed by §4).  The detecting node
sends an inform wave clockwise; it crowns that processor on the way.
The leader is therefore not necessarily the maximum-uid node.
"""

from models import Message
from constants import C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED, PAUSE_DUR

PSEUDO_LINES = [
    (None,            0, "on start:"),
    ('init',          1, "  send <id,0> both dirs"),
    ('init',          1, "  wait for <u1,0>, <u2,0>"),
    ('vlt_local_min', 1, "  if uid < u1 and uid < u2:"),
    ('vlt_local_min', 2, "    ID=max(u1,u2); DIR→min"),
    ('vlt_local_min', 2, "    goto active"),
    (None,            0, ""),
    (None,            0, "active (value v, phase p):"),
    ('vlt_active',    1, "  PNUM=p+1"),
    ('vlt_active',    1, "  send <v,PNUM,q=1> in DIR"),
    (None,            0, ""),
    (None,            0, "observant on <v,p,q>:"),
    ('vlt_discard',   1, "  p < PNUM: discard"),
    ('vlt_relay',     1, "  p > PNUM: relay <v,p,0>"),
    ('vlt_inaug',     1, "  v==ID: inaugurate"),
    ('vlt_bypass',    1, "  crossed own msg, was active:"),
    ('vlt_bypass',    2, "    discard"),
    ('vlt_collide',   1, "  crossed own msg, q==1:"),
    ('vlt_collide',   2, "    ID=max; DIR→min; active"),
    ('vlt_chase',     1, "  v<ID: DIR←src; goto active"),
    ('vlt_stop',      1, "  v>ID: stop probe"),
]


class _Held:
    """Probe queued at a node that has not finished its initialization."""
    __slots__ = ('value', 'phase', 'direction', 'q', 'msg_type', 'dst', 'deferred',
                 'state', 'timer', 'opacity', '_discard_dur', 'vlt_send')

    def __init__(self, msg):
        self.value     = msg.value
        self.phase     = msg.phase
        self.direction = msg.direction
        self.q         = getattr(msg, 'q', 0)
        self.msg_type  = msg.msg_type
        self.dst       = msg.dst
        self.deferred  = None


def _opposite(direction):
    return 'ccw' if direction == 'cw' else 'cw'


def _send(sim, value, from_node, direction, phase, msg_type='probe', q=0):
    if direction == 'cw':
        dst_idx  = (from_node.idx + 1) % sim.n
        link_idx = from_node.idx
    else:
        dst_idx  = (from_node.idx - 1 + sim.n) % sim.n
        link_idx = dst_idx
    dst = sim.nodes[dst_idx]
    msg = Message(value, from_node, dst, sim.link_speeds[link_idx],
                  direction=direction, msg_type=msg_type, phase=phase)
    msg.q = q
    sim.messages.append(msg)
    sim.stats['created'] += 1


def _activate(node, msg):
    """The 'active' step: PNUM := PNUM + 1, then send <ID, PNUM, q=1> in DIR.

    The state change happens now, at the decision; only the send waits for
    the arrival pause, so messages arriving meanwhile see the new phase."""
    node.vlt_pnum   += 1
    node.vlt_sent    = True   # this node is the active originator for this phase
    node.vlt_out_dir = node.vlt_dir
    msg.vlt_send     = (node.vlt_id, node.vlt_dir, node.vlt_pnum)
    msg.deferred     = 'vlt_go_active'


def _crown(sim, node, msg):
    """Make *node* the leader (it owns the inaugurated ID)."""
    node.state    = 'leader'
    node.informed = True
    sim.leader    = node
    sim.phase     = 'done'
    node.trigger_flash(C_NODE_LEADER, 1.5)
    msg.state = 'leader'
    msg.timer = 1.5


def init_messages(sim):
    for node in sim.nodes:
        node.vlt_pnum      = 0
        node.vlt_id        = node.uid
        node.vlt_dir       = 'cw'      # placeholder; overwritten before first use
        node.vlt_init_buf  = None      # (value, direction) of first init msg received
        node.vlt_init_done = False     # both phase-0 messages processed
        node.vlt_early     = []        # probes received before init completed
        node.vlt_sent      = False     # True only when this node is the active originator
        node.vlt_out_dir   = None      # direction of this node's phase-PNUM message
        _send(sim, node.uid, node, 'cw',  0, 'init')
        _send(sim, node.uid, node, 'ccw', 0, 'init')


def on_arrive(sim, msg):
    node = msg.dst

    # ── Inform propagation (always handled, even after done) ───────────────
    if msg.msg_type == 'inform':
        if node.informed or node.state == 'leader':
            msg.deferred = 'discard'
            return
        node.informed = True
        if node.uid == msg.value and sim.leader is None:
            msg.deferred = 'vlt_inform_crown'
        else:
            node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)
            msg.deferred = 'vlt_inform_relay'
        return

    if node.informed or node.state == 'leader':
        msg.deferred = 'discard'
        return

    # ── Initialization phase (phase 0, msg_type == 'init') ─────────────────
    if msg.msg_type == 'init':
        _handle_init(sim, msg, node)
        return

    if not node.vlt_init_done:
        # Algorithm E waits for both phase-0 messages before anything else.
        node.vlt_early.append(_Held(msg))
        msg.deferred = 'discard'
        return

    # ── Election probe <v, p, q> ────────────────────────────────────────────
    v = msg.value
    p = msg.phase
    q = getattr(msg, 'q', 0)

    if p < node.vlt_pnum:
        # Stale message from an old phase
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_discard', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'
        return

    if p > node.vlt_pnum:
        # Future-phase message: update state and relay in same direction
        node.vlt_pnum    = p
        node.vlt_id      = v
        node.vlt_dir     = msg.direction
        node.vlt_sent    = False   # we're a relay node, not the originator
        node.vlt_out_dir = msg.direction
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_relay', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'vlt_relay'
        return

    # p == vlt_pnum: terminal case for this processor in this phase
    if v == node.vlt_id:
        node.informed = True
        node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_inaug', 'node': node, 'timer': PAUSE_DUR}
        msg.vlt_send  = (node.vlt_id, None, p)
        msg.deferred  = 'vlt_inaugurate'
        return

    # §4: did this message cross our own phase-p message inside the link?
    bypass = (node.vlt_out_dir is not None
              and msg.direction == _opposite(node.vlt_out_dir))

    if bypass and node.vlt_sent:
        # (i) We were active in phase p: the neighbour's relayed message is void.
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_bypass', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'

    elif bypass and q == 1:
        # (ii) We only relayed, the neighbour was active: the two messages
        # would have collided here under half-duplex links.  Chase the smaller
        # one with the larger value.  Our relayed value came from the side
        # opposite to vlt_out_dir; v came from the vlt_out_dir side.
        if v > node.vlt_id:
            node.vlt_dir = _opposite(node.vlt_out_dir)
            node.vlt_id  = v
        else:
            node.vlt_dir = node.vlt_out_dir
        node.dominated = True
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_collide', 'node': node, 'timer': PAUSE_DUR}
        _activate(node, msg)

    elif v < node.vlt_id:
        # Smaller probe arrives → this node chases the larger candidate back
        # DIR points toward the sender of the smaller probe
        node.vlt_dir  = _opposite(msg.direction)
        node.dominated = True
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_chase', 'node': node, 'timer': PAUSE_DUR}
        _activate(node, msg)

    else:
        # v > vlt_id: larger probe arrives → stop it; stay observant
        node.vlt_id   = v    # optional per paper; ensures ID is always the best seen
        node.dominated = True
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_stop', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred  = 'discard'


def _handle_init(sim, msg, node):
    """Process an initialization (phase-0) message."""
    if node.vlt_init_buf is None:
        # First of the two expected init messages: buffer and wait
        node.vlt_init_buf = (msg.value, msg.direction)
        msg.deferred = 'discard'
        return

    # Second init message received: make the active/observant decision
    u1, d1 = node.vlt_init_buf
    u2, d2 = msg.value, msg.direction
    node.vlt_init_buf  = None
    node.vlt_init_done = True
    uid = node.uid

    if uid < u1 and uid < u2:
        # Local minimum → become active
        # ID = max neighbour; DIR toward min neighbour (opposite of how min msg traveled)
        if u1 >= u2:
            node.vlt_id  = u1
            node.vlt_dir = _opposite(d2)   # toward u2 (the smaller)
        else:
            node.vlt_id  = u2
            node.vlt_dir = _opposite(d1)   # toward u1 (the smaller)
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'vlt_local_min', 'node': node, 'timer': PAUSE_DUR}
        _activate(node, msg)
    else:
        # Not a local minimum → stay observant
        node.vlt_id = max(uid, u1, u2)
        if uid < node.vlt_id:
            node.dominated = True
            node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        msg.deferred = 'vlt_init_observant'


def _replay_early(sim, node):
    """Process probes that arrived before this node finished initializing."""
    early, node.vlt_early = node.vlt_early, []
    for held in early:
        on_arrive(sim, held)
        if held.deferred not in (None, 'discard'):
            handle_deferred(sim, held)


def handle_deferred(sim, msg):
    node = msg.dst

    if msg.deferred == 'vlt_inform_relay':
        # Relay inform CW until it wraps back to an informed node
        _send(sim, msg.value, node, 'cw', 0, 'inform')
        sim.stats['forwards'] += 1
        return

    if msg.deferred == 'vlt_inform_crown':
        _crown(sim, node, msg)
        _send(sim, msg.value, node, 'cw', 0, 'inform')
        sim.stats['forwards'] += 1
        return

    if msg.deferred == 'vlt_inaugurate':
        # The leader is the owner of the inaugurated ID; if that is not this
        # node, the inform wave crowns it on the way round.
        leader_id = msg.vlt_send[0]
        if node.uid == leader_id and sim.leader is None:
            _crown(sim, node, msg)
        else:
            msg.state = 'discarded'
            msg.timer = msg._discard_dur = PAUSE_DUR * 1.2
            msg.opacity = 255
        _send(sim, leader_id, node, 'cw', 0, 'inform')
        return

    if node.informed or node.state == 'leader':
        return

    if msg.deferred == 'vlt_relay':
        # Relay probe in the same direction it was traveling; q is cleared
        _send(sim, msg.value, node, msg.direction, msg.phase)
        sim.stats['forwards'] += 1

    elif msg.deferred == 'vlt_go_active':
        value, direction, phase = msg.vlt_send
        sim.highlight = {'line': 'vlt_active', 'node': node, 'timer': PAUSE_DUR}
        _send(sim, value, node, direction, phase, q=1)
        sim.stats['forwards'] += 1

    if msg.msg_type == 'init' and node.vlt_init_done and node.vlt_early:
        _replay_early(sim, node)
