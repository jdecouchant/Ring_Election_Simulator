"""Korach-Rotem-Santoro (1984) bidirectional ring election — §4 improved algorithm.

Implements the improved algorithm from §4 of:
  E. Korach, D. Rotem & N. Santoro,
  "Distributed election in a circle without a global sense of orientation",
  Int. J. Computer Mathematics 16:2, 115-124, 1984.

Three phases:

Phase 1 – Election
  All processors start as E-candidates (all are initiators):
    send E(id) in both directions; status := e-cand

  E-candidate – wait for E from both directions (vl from left, vr from right):
    if vl == vr == id: status := elected; start Phase 2
    else:
      y = max(vl, vr, id)
      §4 optimisation – only a positive A(1) is sent to the winning side;
      no A(0) is sent to the losing side. The losing side will receive an
      implicit negative acknowledgement when the next-stage E arrives from
      that direction (paper §4: "every E message generated at the beginning
      of stage j+1 will act as an implicit negative acknowledgement for the
      jth stage").
      if y == vl: send A(1) to left (CCW)
      if y == vr: send A(1) to right (CW)
      status := a-cand

  A-candidate – wait for an ack from both directions (ackl, ackr).
    An ack is either an explicit A(1) message or an implicit A(0) signalled
    by the arrival of the next-stage E from that direction.
    if ackl == 1 and ackr == 1: send E(id) both; status := e-cand
    else (any implicit or explicit 0):  status := passive

    An E arriving from a direction that already gave an explicit A(1) is
    not an ack: it is the next-stage E of the neighbouring winner and is
    held until this node starts its next E-candidate stage (or relayed if
    it goes passive).

  Passive – relay every E and A message unchanged.

Phase 2 – Extrema-finding + termination (combined, no separate T phase)
  Elected node sends Q(id) in BOTH directions simultaneously.
  Each passive node relays max(id, value) in the same direction.
  A passive node that has received Q from BOTH directions has the ring maximum
  from each half and terminates immediately — no T broadcast is needed.
  When both Qs return to the elected node it declares itself leader.

Convention: CW messages travel clockwise (toward successor).
  "left" of a node = CCW side (predecessor); "right" = CW side (successor).
  A CW-traveling message arrives from the left; CCW-traveling from the right.
  vl = krs_E_cw  (E received via CW message, i.e., from left)
  vr = krs_E_ccw (E received via CCW message, i.e., from right)
  A(1) is sent CCW (to left) if vl won; A(1) is sent CW (to right) if vr won.
"""

from models import Message
from constants import (C_FLASH_FWD, C_FLASH_DISC, C_NODE_LEADER, C_NODE_INFORMED,
                       C_NODE_DEF, PAUSE_DUR)

PSEUDO_LINES = [
    (None,           0, "on start:"),
    ('init',         1, "  send E(id) → ←; e-cand"),
    (None,           0, ""),
    (None,           0, "on E(v) [e-cand]:"),
    ('krs_elected',  1, "  both==id → elected; Q → ←"),
    ('krs_vote',     1, "  else: y=max; A(1)→winner; a-cand"),
    (None,           0, ""),
    (None,           0, "on E(v) [a-cand]:"),
    ('krs_passive',  1, "  implicit A(0); relay →"),
    (None,           0, ""),
    (None,           0, "on A(1) [a-cand]:"),
    ('krs_advance',  1, "  both==1: E(id) both; e-cand"),
    ('krs_passive',  1, "  any==0: passive"),
    (None,           0, ""),
    (None,           0, "on Q(v) [passive]:"),
    ('krs_q',        1, "  relay max(id,v) →"),
    ('krs_q_done',   1, "  if both dirs: terminate"),
    (None,           0, ""),
    (None,           0, "on Q(v) [elected]:"),
    ('krs_q_return', 1, "  if both dirs: leader"),
]


# ── helpers ───────────────────────────────────────────────────────────────────

class _Msg:
    """Minimal message proxy for re-injecting buffered (value, direction) pairs
    back through the standard arrival handlers without creating a full Message."""
    __slots__ = ('value', 'direction', 'msg_type', 'dst', 'deferred')
    def __init__(self, value, direction):
        self.value     = value
        self.direction = direction
        self.msg_type  = 'e'
        self.dst       = None
        self.deferred  = None


def _send(sim, value, from_node, direction, msg_type):
    if direction == 'cw':
        dst_idx  = (from_node.idx + 1) % sim.n
        link_idx = from_node.idx
    else:
        dst_idx  = (from_node.idx - 1) % sim.n
        link_idx = dst_idx
    dst = sim.nodes[dst_idx]
    sim.messages.append(Message(value, from_node, dst,
                                sim.link_speeds[link_idx],
                                direction=direction, msg_type=msg_type))
    sim.stats['created'] += 1


def _relay(sim, msg, node):
    _send(sim, msg.value, node, msg.direction, msg.msg_type)
    sim.stats['forwards'] += 1


# ── init ──────────────────────────────────────────────────────────────────────

def init_messages(sim):
    for node in sim.nodes:
        node.krs_status    = 'e-cand'  # 'e-cand' | 'a-cand' | 'passive' | 'elected'
        node.krs_E_cw      = None      # E value buffered from CW message (from left)
        node.krs_E_ccw     = None      # E value buffered from CCW message (from right)
        node.krs_A_cw      = None      # A vote buffered from CW message (ackl)
        node.krs_A_ccw     = None      # A vote buffered from CCW message (ackr)
        node.krs_pending_A = []        # A messages received while e-cand, not yet consumed
        node.krs_pending_E = []        # E messages received while e-cand for already-filled direction
        node.krs_next_E    = []        # next-stage E messages received while a-cand
        node.krs_Q_cw      = None      # value carried by Q received from CW direction
        node.krs_Q_ccw     = None      # value carried by Q received from CCW direction
        _send(sim, node.uid, node, 'cw',  'e')
        _send(sim, node.uid, node, 'ccw', 'e')


# ── arrival ───────────────────────────────────────────────────────────────────

def on_arrive(sim, msg):
    node = msg.dst
    t    = msg.msg_type

    # Q messages bypass the phase-done guard (they travel after election)
    if t == 'q':
        _on_q(sim, msg, node)
        return

    if node.informed or node.krs_status == 'elected' or node.state == 'leader':
        msg.deferred = 'discard'
        return

    if t == 'e':
        _on_e(sim, msg, node)
    elif t == 'a':
        _on_a(sim, msg, node)
    else:
        msg.deferred = 'discard'


def _on_e(sim, msg, node):
    status = node.krs_status

    if status != 'e-cand':
        if status == 'elected':
            msg.deferred = 'discard'
        elif status == 'a-cand':
            # §4 optimisation: an E arriving from direction d is an implicit
            # A(0) for that direction. Record it in the A-slot (only if the
            # slot is still empty — an explicit A(1) already received wins),
            # then relay the E so it continues around the ring.
            # Exception: if this direction already delivered an explicit A(1),
            # the E cannot be a negative ack — it is the next-stage E of the
            # neighbouring winner, addressed to this node as a future
            # E-candidate.  Hold it for the next stage instead of relaying it.
            slot = node.krs_A_cw if msg.direction == 'cw' else node.krs_A_ccw
            if slot == 1:
                node.krs_next_E.append((msg.value, msg.direction))
                msg.deferred = 'discard'
                return
            filled = False
            if msg.direction == 'cw':
                if node.krs_A_cw is None:
                    node.krs_A_cw = 0
                    filled = True
            else:
                if node.krs_A_ccw is None:
                    node.krs_A_ccw = 0
                    filled = True
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            if filled and node.krs_A_cw is not None and node.krs_A_ccw is not None:
                # This E filled the last empty slot; relay E then decide.
                msg.deferred = 'krs_relay_e_and_twoA'
            else:
                # Slot was already filled by an explicit A — twoA is already
                # pending from that A message; just relay the E.
                msg.deferred = 'krs_relay_e'
        else:
            # passive: relay immediately
            node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
            msg.deferred = 'krs_relay_e'
        return

    # E-candidate: buffer the incoming value
    if msg.direction == 'cw':
        if node.krs_E_cw is not None:
            # A second E from CW arrived before we got CCW — this is a later-stage
            # E from a faster part of the ring. Buffer it: once we transition to
            # a-cand it acts as an implicit A(0) for CW and must be relayed.
            node.krs_pending_E.append((msg.value, msg.direction))
            msg.deferred = 'discard'
            return
        node.krs_E_cw = msg.value
    else:
        if node.krs_E_ccw is not None:
            node.krs_pending_E.append((msg.value, msg.direction))
            msg.deferred = 'discard'
            return
        node.krs_E_ccw = msg.value

    if node.krs_E_cw is None or node.krs_E_ccw is None:
        # Still waiting for the other direction
        msg.deferred = 'discard'
        return

    # Both E received – decide
    node.trigger_flash(C_NODE_DEF, PAUSE_DUR)
    msg.deferred = 'krs_twoE'


def _on_a(sim, msg, node):
    status = node.krs_status

    if status != 'a-cand':
        if status == 'elected':
            msg.deferred = 'discard'
        elif status == 'e-cand':
            # A replies to this node's own outgoing E can arrive before the
            # second E has been received (fast link on one side). Buffer and
            # inject when the node transitions to a-cand.
            node.krs_pending_A.append((msg.value, msg.direction))
            msg.deferred = 'discard'
        else:
            # passive: relay immediately
            msg.deferred = 'krs_relay_a'
        return

    # A-candidate: buffer the incoming vote
    if msg.direction == 'cw':
        if node.krs_A_cw is not None:
            msg.deferred = 'krs_relay_a'   # slot already filled; relay through
            return
        node.krs_A_cw = msg.value
    else:
        if node.krs_A_ccw is not None:
            msg.deferred = 'krs_relay_a'
            return
        node.krs_A_ccw = msg.value

    if node.krs_A_cw is None or node.krs_A_ccw is None:
        # Still waiting for the other direction
        msg.deferred = 'discard'
        return

    # Both A received – decide
    if node.krs_A_cw == 1 and node.krs_A_ccw == 1:
        node.trigger_flash(C_NODE_DEF, PAUSE_DUR)
        sim.highlight = {'line': 'krs_advance', 'node': node, 'timer': PAUSE_DUR}
    else:
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'krs_passive', 'node': node, 'timer': PAUSE_DUR}
    msg.deferred = 'krs_twoA'


def _on_q(sim, msg, node):
    if node.krs_status == 'elected':
        # Q has circled the ring and returned to the elected node.
        # Record the value from this direction; once both directions have
        # returned, the node has the global maximum and declares leadership.
        if msg.direction == 'cw':
            node.krs_Q_cw = msg.value
        else:
            node.krs_Q_ccw = msg.value
        if node.krs_Q_cw is not None and node.krs_Q_ccw is not None:
            node.trigger_flash(C_NODE_LEADER, PAUSE_DUR)
            sim.highlight = {'line': 'krs_q_return', 'node': node, 'timer': PAUSE_DUR}
            msg.deferred = 'krs_q_return'
        else:
            msg.deferred = 'discard'   # waiting for the other Q direction
        return

    # Passive node: record Q from this direction, then relay it.
    # When both directions have been seen, terminate (no T message needed).
    if msg.direction == 'cw':
        node.krs_Q_cw = msg.value
    else:
        node.krs_Q_ccw = msg.value
    node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
    if node.krs_Q_cw is not None and node.krs_Q_ccw is not None:
        # Both halves of the ring have been traversed; relay then terminate.
        sim.highlight = {'line': 'krs_q_done', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'krs_relay_q_and_done'
    else:
        sim.highlight = {'line': 'krs_q', 'node': node, 'timer': PAUSE_DUR}
        msg.deferred = 'krs_relay_q'


# ── deferred ──────────────────────────────────────────────────────────────────

def handle_deferred(sim, msg):
    node = msg.dst
    d    = msg.deferred

    if d == 'krs_relay_e' or d == 'krs_relay_a':
        _relay(sim, msg, node)

    elif d == 'krs_relay_e_and_twoA':
        # §4: E served as implicit A(0) completing the ack pair. Relay the E
        # first so it continues around the ring, then execute the a-cand decision
        # (which will always be passive since at least one ack is 0).
        _relay(sim, msg, node)
        node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
        sim.highlight = {'line': 'krs_passive', 'node': node, 'timer': PAUSE_DUR}
        _exec_twoA(sim, msg, node)

    elif d == 'krs_relay_q':
        # Relay Q in same direction, updating carried value to ring max so far
        new_val = max(node.uid, msg.value)
        _send(sim, new_val, node, msg.direction, 'q')
        sim.stats['forwards'] += 1

    elif d == 'krs_relay_q_and_done':
        # Relay Q then terminate: both halves have been traversed, no T needed.
        new_val = max(node.uid, msg.value)
        _send(sim, new_val, node, msg.direction, 'q')
        sim.stats['forwards'] += 1
        node.informed = True
        node.trigger_flash(C_NODE_INFORMED, PAUSE_DUR)

    elif d == 'krs_q_return':
        # Both Q directions have returned; the elected node is now the leader.
        node.state = 'leader'
        sim.leader = node
        sim.phase  = 'done'

    elif d == 'krs_twoE':
        _exec_twoE(sim, msg, node)

    elif d == 'krs_twoA':
        _exec_twoA(sim, msg, node)


# ── two-E decision ────────────────────────────────────────────────────────────

def _exec_twoE(sim, msg, node):
    """Process the two buffered E values received by an E-candidate (paper §2)."""
    vl  = node.krs_E_cw    # value from left  (arrived via CW message)
    vr  = node.krs_E_ccw   # value from right (arrived via CCW message)
    uid = node.uid
    node.krs_E_cw = node.krs_E_ccw = None

    if vl == uid and vr == uid:
        # Own E probes returned from both sides → this node is elected.
        node.krs_status    = 'elected'
        node.krs_pending_A = []   # discard stale buffered votes
        node.krs_pending_E = []   # discard stale buffered E messages
        node.krs_Q_cw      = None # will be set when Q sent CW returns
        node.krs_Q_ccw     = None # will be set when Q sent CCW returns
        sim.highlight = {'line': 'krs_elected', 'node': node, 'timer': PAUSE_DUR}
        # Phase 2: send Q in both directions simultaneously.
        # Passive nodes terminate when Q arrives from both sides (no T needed).
        _send(sim, uid, node, 'cw',  'q')
        _send(sim, uid, node, 'ccw', 'q')
    else:
        # §4 optimisation: only send A(1) to the winning side. The losing
        # side receives no A(0); it learns of its defeat implicitly when the
        # next-stage E arrives from that direction (paper §4).
        y = max(vl, vr, uid)
        if y == vl:
            _send(sim, 1, node, 'ccw', 'a')   # positive vote for left-side winner
        if y == vr:
            _send(sim, 1, node, 'cw',  'a')   # positive vote for right-side winner
        node.krs_status = 'a-cand'
        node.krs_A_cw   = None
        node.krs_A_ccw  = None
        node.trigger_flash(C_FLASH_FWD, PAUSE_DUR)
        sim.highlight = {'line': 'krs_vote', 'node': node, 'timer': PAUSE_DUR}

        # 1. Drain explicit A votes received while e-cand. These take priority:
        #    an explicit A(1) must not be overwritten by an implicit A(0) from E.
        pending_a = node.krs_pending_A
        node.krs_pending_A = []
        for value, direction in pending_a:
            if direction == 'cw':
                if node.krs_A_cw is None:
                    node.krs_A_cw = value
            else:
                if node.krs_A_ccw is None:
                    node.krs_A_ccw = value
        if node.krs_A_cw is not None and node.krs_A_ccw is not None:
            _exec_twoA(sim, msg, node)

        # 2. Drain E messages buffered while e-cand for an already-filled direction.
        #    Re-inject each through _on_e so the correct logic applies regardless
        #    of how the node's status changed during step 1:
        #      - still a-cand → implicit A(0) + relay (§4)
        #      - now e-cand   → buffer into krs_E_* slots (competitor E, new stage)
        #      - now passive  → plain relay
        pending_e = node.krs_pending_E
        node.krs_pending_E = []
        for value, direction in pending_e:
            pm = _Msg(value, direction)
            _on_e(sim, pm, node)
            d = pm.deferred
            if d == 'krs_relay_e':
                _send(sim, value, node, direction, 'e')
                sim.stats['forwards'] += 1
            elif d == 'krs_relay_e_and_twoA':
                _send(sim, value, node, direction, 'e')
                sim.stats['forwards'] += 1
                node.trigger_flash(C_FLASH_DISC, PAUSE_DUR)
                sim.highlight = {'line': 'krs_passive', 'node': node, 'timer': PAUSE_DUR}
                _exec_twoA(sim, pm, node)
            elif d == 'krs_twoE':
                _exec_twoE(sim, pm, node)
            # 'discard' → _on_e already updated node state (e.g. buffered into krs_E_*)


# ── two-A decision ────────────────────────────────────────────────────────────

def _exec_twoA(sim, msg, node):
    """Process the two acks received by an A-candidate (paper §4 improved).

    An ack is either an explicit A(1) message or an implicit A(0) recorded
    when the next-stage E arrived from that direction.
    """
    ackl = node.krs_A_cw    # ack from left  (CW direction → ackl)
    ackr = node.krs_A_ccw   # ack from right (CCW direction → ackr)
    node.krs_A_cw = node.krs_A_ccw = None

    if ackl == 1 and ackr == 1:
        # Both directions gave positive acks → advance to next election stage.
        node.krs_status = 'e-cand'
        node.krs_E_cw   = None
        node.krs_E_ccw  = None
        _send(sim, node.uid, node, 'cw',  'e')
        _send(sim, node.uid, node, 'ccw', 'e')
        # Inject next-stage E messages held while a-cand (see _on_e).
        held, node.krs_next_E = node.krs_next_E, []
        for value, direction in held:
            pm = _Msg(value, direction)
            _on_e(sim, pm, node)
            if pm.deferred == 'krs_twoE':
                _exec_twoE(sim, pm, node)
    else:
        # At least one ack was 0 (explicit or implicit) → become passive.
        node.krs_status = 'passive'
        node.dominated  = True
        # Held next-stage E messages are not ours any more: pass them on.
        held, node.krs_next_E = node.krs_next_E, []
        for value, direction in held:
            _send(sim, value, node, direction, 'e')
            sim.stats['forwards'] += 1
