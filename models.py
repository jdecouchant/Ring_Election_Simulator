"""Core data classes: Node, Message, TextInput."""

import math
import pygame

import layout
from constants import (
    C_NODE_DEF, C_NODE_PASSIVE, C_NODE_LEADER, C_NODE_INFORMED,
    C_MSG_ACTIVE, C_MSG_DISC, C_MSG_LEADER, C_MSG_ECHO,
    C_TEXT, C_BORDER, C_BG, PAUSE_DUR, TRAVEL_SPEED,
)
from utils import lerp, blend


# ── Node ───────────────────────────────────────────────────────────────────────
class Node:
    def __init__(self, idx, uid, x, y, node_r, is_initiator=True):
        self.idx          = idx
        self.uid          = uid
        self.x, self.y    = float(x), float(y)
        self.r            = node_r
        self.is_initiator = is_initiator
        self.state        = 'unknown'   # 'unknown' | 'leader'
        self.dominated    = False       # initiator that forwarded a larger ID
        self.informed     = False       # knows the election result (turns yellow)
        self.flash        = 0.0
        self.flash_col    = C_NODE_DEF
        self.pending      = None        # ID currently shown in inbox box
        self.pending_struck = False     # draw strikethrough on pending value
        self.max_seen     = uid if is_initiator else 0
        self.max_seen_cw  = 0           # max probe value seen going CW (bidirectional algos)
        self.max_seen_ccw = 0           # max probe value seen going CCW (bidirectional algos)
        # Hirschberg-Sinclair state (harmless defaults for other algorithms)
        self.hs_active    = True
        self.hs_phase     = 0
        self.hs_echo_cw   = False
        self.hs_echo_ccw  = False
        # Franklin state (harmless defaults for other algorithms)
        self.fr_active    = True
        self.fr_phase     = 0
        self.fr_buf_cw    = None
        self.fr_buf_ccw   = None
        self.fr_held_cw   = None   # (value, phase) buffered future-phase CW probe
        self.fr_held_ccw  = None   # (value, phase) buffered future-phase CCW probe
        # Dolev-Klawe-Rodeh state
        self.dkr_state    = 'active'  # 'active' | 'waiting' | 'passive'
        self.dkr_phase    = 0
        self.dkr_max      = -1        # max(v): value currently represented (uid on init)
        # Peterson state (harmless defaults for other algorithms)
        self.pet_active   = True
        self.pet_tid      = -1   # temporary identifier (uid on init)
        self.pet_ntid     = -1   # tid of the nearest active left neighbour
        # Itai-Rodeh state
        self.ir_active    = True
        self.ir_round     = 0

    @property
    def pos(self):
        return (int(self.x), int(self.y))

    @property
    def box_center(self):
        """Center of the inbox box, offset radially outward from the ring."""
        dx   = self.x - layout.RING_CX
        dy   = self.y - layout.RING_CY
        dist = math.hypot(dx, dy) or 1
        offset = self.r + 18
        return (int(self.x + dx / dist * offset),
                int(self.y + dy / dist * offset))

    def trigger_flash(self, color, duration):
        self.flash     = duration
        self.flash_col = color

    def _base_color(self):
        if self.state == 'leader':
            return C_NODE_LEADER
        if self.informed:
            return C_NODE_INFORMED
        if not self.is_initiator or self.dominated:
            return C_NODE_PASSIVE
        return C_NODE_DEF

    def current_color(self):
        base = self._base_color()
        if self.state == 'leader' or self.informed:
            return base   # no flash override once result is known
        if self.flash > 0:
            t = min(self.flash / PAUSE_DUR, 1.0)
            return blend(base, self.flash_col, t)
        return base

    def update(self, dt):
        self.flash = max(0.0, self.flash - dt)


# ── Message ────────────────────────────────────────────────────────────────────
class Message:
    def __init__(self, value, src_node, dst_node, link_speed=None,
                 direction='cw', msg_type='probe', hops_remaining=1, phase=0):
        self.value          = value
        self.src            = src_node
        self.dst            = dst_node
        self.link_speed     = link_speed if link_speed is not None else TRAVEL_SPEED
        self.deferred       = None
        self.prog           = 0.0
        self.state          = 'traveling'   # 'traveling' | 'arriving' | 'discarded' | 'leader'
        self.timer          = 0.0
        self.opacity        = 255
        # HS-specific fields (harmless defaults for other algorithms)
        self.direction      = direction       # 'cw' | 'ccw'
        self.msg_type       = msg_type        # 'probe' | 'echo'
        self.hops_remaining = hops_remaining
        self.phase          = phase

    @property
    def pos(self):
        x = lerp(self.src.x, self.dst.x, self.prog)
        y = lerp(self.src.y, self.dst.y, self.prog)
        return (int(x), int(y))

    def base_color(self):
        if self.state == 'discarded':
            return C_MSG_DISC
        if self.state == 'leader':
            return C_MSG_LEADER
        if self.msg_type == 'echo':
            return C_MSG_ECHO
        if self.msg_type == 'inform':
            return C_MSG_LEADER
        return C_MSG_ACTIVE


# ── TextInput widget ────────────────────────────────────────────────────────────
class TextInput:
    def __init__(self, rect, max_len=9, allow_decimal=False):
        self.rect          = rect
        self.text          = ''
        self.focused       = False
        self.max_len       = max_len
        self.allow_decimal = allow_decimal

    @property
    def seed(self):
        return int(self.text) if self.text else None

    def handle_click(self, pos):
        self.focused = self.rect.collidepoint(pos)

    def handle_key(self, event):
        """Handle a KEYDOWN event. Returns True if Enter was pressed."""
        if event.key == pygame.K_RETURN:
            self.focused = False
            return True
        elif event.key == pygame.K_ESCAPE:
            self.focused = False
        elif event.key == pygame.K_BACKSPACE:
            self.text = self.text[:-1]
        elif event.key == pygame.K_v and (pygame.key.get_mods() & pygame.KMOD_CTRL):
            try:
                import tkinter
                _root = tkinter.Tk()
                _root.withdraw()
                pasted = _root.clipboard_get()
                _root.destroy()
            except Exception:
                pasted = ''
            for ch in pasted:
                if ch.isdigit() and len(self.text) < self.max_len:
                    self.text += ch
                elif (self.allow_decimal and ch == '.'
                      and '.' not in self.text and len(self.text) < self.max_len):
                    self.text += ch
        elif event.unicode.isdigit() and len(self.text) < self.max_len:
            self.text += event.unicode
        elif (self.allow_decimal and event.unicode == '.'
              and '.' not in self.text and len(self.text) < self.max_len):
            self.text += '.'
        return False

    def draw(self, screen, font):
        border_col = C_NODE_DEF if self.focused else C_BORDER
        pygame.draw.rect(screen, C_BG,        self.rect, border_radius=4)
        pygame.draw.rect(screen, border_col,  self.rect, 1, border_radius=4)
        display = self.text + ('|' if self.focused else '')
        surf = font.render(display, True, C_TEXT)
        screen.blit(surf, surf.get_rect(midleft=(self.rect.x + 5, self.rect.centery)))
