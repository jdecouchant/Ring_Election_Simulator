"""Pygame renderer — reads simulation state, never writes it."""

import math

import pygame

import layout
from constants import (
    C_BG, C_PANEL, C_BORDER, C_EDGE, C_ARROW,
    C_NODE_DEF, C_NODE_LEADER,
    C_TEXT, C_TEXT_DIM, C_TEXT_GOLD, C_TEXT_GREEN, C_TEXT_RED,
    ALGO_NAMES, ALGO_CYCLE, BIDIRECTIONAL_ALGOS,
    SCENARIO_NAMES, COMPLEXITY, ALGO_SUMMARIES,
)
from utils import lerp, blend, draw_arrowhead, ring_sizes
from models import TextInput
from algorithms import MODULES

# Highlight-key → text color mapping (shared across all pseudocode renderings)
_LINE_COLS = {
    'init':        C_TEXT_GREEN,
    'passive':     C_TEXT_GREEN,
    'leader':      C_TEXT_GOLD,
    'forward':     C_TEXT_GREEN,
    'discard':     C_TEXT_RED,
    'done':        C_TEXT_DIM,
    'wake':        C_TEXT_GREEN,
    'hs_leader':   C_TEXT_GOLD,
    'hs_reject':   C_TEXT_RED,
    'hs_passive':  C_TEXT_RED,
    'hs_relay':    C_TEXT_GREEN,
    'hs_advance':  C_TEXT_GREEN,
    'hs_inform':   C_TEXT_GOLD,
    'fr_relay':    C_TEXT_GREEN,
    'fr_cross':    C_TEXT_GOLD,
    'fr_buf':      C_TEXT_GREEN,
    'fr_leader':   C_TEXT_GOLD,
    'fr_advance':  C_TEXT_GREEN,
    'fr_passive':  C_TEXT_RED,
    'fr_inform':   C_TEXT_GOLD,
    'fr2_leader':  C_TEXT_GOLD,
    'fr2_passive': C_TEXT_RED,
    'fr2_cross':   C_TEXT_GOLD,
    'fr2_relay':   C_TEXT_GREEN,
    'dkr_leader':  C_TEXT_GOLD,
    'dkr_relay':   C_TEXT_GREEN,
    'dkr_pass':    C_TEXT_RED,
    'dkr_adv':     C_TEXT_GREEN,
    'dkr_short':   C_TEXT_RED,
    'dkr_survive': C_TEXT_GREEN,
    'dkr_lazy':    C_TEXT_GREEN,
    'dkr_lazy_d':  C_TEXT_RED,
    'pet_leader':  C_TEXT_GOLD,
    'pet_near':    C_TEXT_GREEN,
    'pet_survive': C_TEXT_GREEN,
    'pet_passive': C_TEXT_RED,
    'pet_relay':   C_TEXT_GREEN,
    'ir_relay':      C_TEXT_GREEN,
    'ir_pass':       C_TEXT_RED,
    'ir_discard':    C_TEXT_RED,
    'ir_collision':  C_TEXT_RED,
    'ir_resend':     C_TEXT_GREEN,
    'rks_lead':    C_TEXT_GOLD,
    'rks_fwd':     C_TEXT_GREEN,
    'rks_disc':    C_TEXT_RED,
    'krs_elected':  C_TEXT_GOLD,
    'krs_vote':     C_TEXT_GREEN,
    'krs_advance':  C_TEXT_GREEN,
    'krs_passive':  C_TEXT_RED,
    'krs_q':        C_TEXT_GREEN,
    'krs_q_done':   C_TEXT_GOLD,
    'krs_q_return': C_TEXT_GOLD,
    'hp_lead':     C_TEXT_GOLD,
    'hp_fwd':      C_TEXT_GREEN,
    'hp_disc':     C_TEXT_RED,
    'alt_leader':  C_TEXT_GOLD,
    'alt_passive': C_TEXT_RED,
    'alt_cross':   C_TEXT_GOLD,
    'alt_survive': C_TEXT_GREEN,
    'alt_relay':   C_TEXT_GREEN,
    'vlt_local_min': C_TEXT_GREEN,
    'vlt_active':    C_TEXT_GREEN,
    'vlt_discard':   C_TEXT_RED,
    'vlt_relay':     C_TEXT_GREEN,
    'vlt_inaug':     C_TEXT_GOLD,
    'vlt_chase':     C_TEXT_GREEN,
    'vlt_stop':      C_TEXT_RED,
    'vlt_bypass':    C_TEXT_RED,
    'vlt_collide':   C_TEXT_GREEN,
    # Bodlaender-van Leeuwen P
    'lp_relay':      C_TEXT_GREEN,
    'lp_leader':     C_TEXT_GOLD,
    'lp_discard':    C_TEXT_RED,
    'lp_inform':     C_TEXT_GOLD,
    # Bodlaender-van Leeuwen D
    'ld_discover':   C_TEXT_GREEN,
    'ld_peak':       C_TEXT_GREEN,
    'ld_nonpeak':    C_TEXT_RED,
    'ld_relay':      C_TEXT_GREEN,
    'ld_leader':     C_TEXT_GOLD,
    'ld_discard':    C_TEXT_RED,
    'ld_inform':     C_TEXT_GOLD,
}


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        pygame.font.init()
        self._font_delta = 0  # adjusted by +/- keys (Ctrl+=, Ctrl+-)
        self._rebuild_fonts()
        self._node_font_cache = {}
        self.seed_box  = TextInput(pygame.Rect(18, layout.H - 120, 90, 22), max_len=10)
        self.n_box     = TextInput(pygame.Rect(18, layout.H - 120, 30, 22), max_len=2)
        self.init_box  = TextInput(pygame.Rect(18, layout.H - 120, 30, 22), max_len=2)
        self.speed_box = TextInput(pygame.Rect(18, layout.H - 120, 50, 22), max_len=6,
                                   allow_decimal=True)
        self.range_box = TextInput(pygame.Rect(18, layout.H - 120, 45, 22), max_len=4)
        self.run_log     = []   # list of (algo_name, msgs, elapsed_str)
        self._logged_sim = None  # reference to last sim whose completion was recorded
        self.hist_scroll          = 0
        self._hist_visible_count  = 0
        self._hist_area_rect      = None  # full history section rect (for wheel hit-test)
        self._hist_track_rect     = None
        self._hist_thumb_rect     = None
        self._hist_dragging       = False
        self._hist_drag_start_y   = 0
        self._hist_drag_start_scroll = 0
        self.pseudo_scroll           = 0
        self._pseudo_content_h       = 0
        self._pseudo_area_rect       = None
        self._pseudo_track_rect      = None
        self._pseudo_thumb_rect      = None
        self._pseudo_dragging        = False
        self._pseudo_drag_start_y    = 0
        self._pseudo_drag_start_scroll = 0
        self.pseudo_hscroll              = 0
        self._pseudo_hcontent_w          = 0
        self._pseudo_htrack_rect         = None
        self._pseudo_hthumb_rect         = None
        self._pseudo_hdragging           = False
        self._pseudo_hdrag_start_x       = 0
        self._pseudo_hdrag_start_hscroll = 0
        self._resize_dragging          = False
        self._resize_drag_start_x      = 0
        self._resize_drag_start_log_w  = 0
        self._ring_dragging            = False
        self._ring_drag_start          = (0, 0)
        self._ring_drag_start_cx       = 0
        self._ring_drag_start_cy       = 0
        # Node radial drag (resize ring)
        self._node_drag_active         = False
        self._node_drag_node_info      = None  # (cx, cy, r) of the dragged node
        self._node_drag_start_r        = 0.0   # distance from ring center at drag start
        self._node_drag_start_zoom     = 1.0
        self._node_drag_did_move       = False
        # Resizable section separators (stored as fractions of content height)
        self._sep_ctrl_frac      = None
        self._sep_hist_frac      = None
        self._sep_ctrl_y_abs     = 0
        self._sep_hist_y_abs     = 0
        self._sep_ctrl_dragging  = False
        self._sep_hist_dragging  = False
        # Controls scrollbar
        self.ctrl_scroll             = 0
        self._ctrl_total             = 0
        self._ctrl_visible_count     = 0
        self._ctrl_area_rect         = None
        self._ctrl_track_rect        = None
        self._ctrl_thumb_rect        = None
        self._ctrl_dragging          = False
        self._ctrl_drag_start_y      = 0
        self._ctrl_drag_start_scroll = 0
        self._lh                     = 19  # updated by _rebuild_fonts
        # Algorithm-picker dropdown
        self._algo_title_rect     = None
        self._algo_dropdown_open  = False
        self._algo_dropdown_rects = []   # list of (algo_key, pygame.Rect)
        self._algo_hovered_key    = None
        # Node ID edit popup
        self._node_hit_areas      = []   # [(cx, cy, r, node_idx, uid), ...] refreshed each draw
        self._resize_popup_anchor = None # (cx, cy, r, node_idx, uid) of clicked node
        self.node_id_box          = TextInput(pygame.Rect(0, 0, 70, 22), max_len=4)
        # Algorithm help popup
        self._help_btn_rect   = None
        self._help_popup_open = False
        self._help_popup_rect = None

    def _rebuild_fonts(self):
        d = self._font_delta
        self.f_title = pygame.font.SysFont('monospace', max(8, 21 + d), bold=True)
        self.f_med   = pygame.font.SysFont('monospace', max(6, 16 + d))
        self.f_sm    = pygame.font.SysFont('monospace', max(5, 13 + d))
        self._lh     = self.f_sm.get_height() + 3

    def change_font_size(self, delta):
        self._font_delta = max(-10, min(20, self._font_delta + delta))
        self._rebuild_fonts()

    def _node_font(self, size):
        if size not in self._node_font_cache:
            self._node_font_cache[size] = pygame.font.SysFont('monospace', size, bold=True)
        return self._node_font_cache[size]

    # ── Main draw ──────────────────────────────────────────────────────────────
    def draw(self, sim):
        still_active = any(m.state in ('traveling', 'arriving') for m in sim.messages)
        if sim.phase == 'done' and not still_active and sim is not self._logged_sim:
            self._logged_sim = sim
            t = sim.elapsed
            full_name  = ALGO_NAMES[sim.algorithm]
            short_name = full_name.split(' (')[0]   # strip year
            self.run_log.append((
                short_name,
                sim.scenario,
                sim.stats['created'],
                f"{int(t // 60):02d}:{t % 60:05.2f}",
            ))
            self.hist_scroll = len(self.run_log)   # will be clamped to max in draw

        self.screen.fill(C_BG)
        self._draw_edges(sim)
        self._draw_messages(sim)
        self._draw_nodes(sim)
        self._draw_hud(sim)
        self._draw_right_panel(sim)
        self._draw_resize_popup(sim)
        if self._help_popup_open:
            self._draw_help_popup(sim)
        pygame.display.flip()

    # ── Edges ──────────────────────────────────────────────────────────────────
    def _draw_edges(self, sim):
        nodes     = sim.nodes
        n         = sim.n
        spd       = sim.link_speeds
        spd_lo    = min(spd)
        spd_hi    = max(spd)
        spd_range = spd_hi - spd_lo if spd_hi > spd_lo else 1.0

        for i in range(n):
            a = nodes[i]
            b = nodes[(i + 1) % n]

            t         = (spd[i] - spd_lo) / spd_range
            thickness = max(1, round(1 + 3 * t))
            color     = blend(C_EDGE, C_ARROW, t)

            pygame.draw.line(self.screen, color, a.pos, b.pos, thickness)

            tx, ty = lerp(a.x, b.x, 0.65), lerp(a.y, b.y, 0.65)
            draw_arrowhead(self.screen, color, (int(tx), int(ty)), b.x - a.x, b.y - a.y)
            if sim.algorithm in BIDIRECTIONAL_ALGOS:
                tx2, ty2 = lerp(a.x, b.x, 0.35), lerp(a.y, b.y, 0.35)
                draw_arrowhead(self.screen, color, (int(tx2), int(ty2)), a.x - b.x, a.y - b.y)

    # ── Messages ───────────────────────────────────────────────────────────────
    def _draw_messages(self, sim):
        for msg in sim.messages:
            pos   = msg.pos
            color = msg.base_color()
            r     = max(9, sim.nodes[0].r - 6)

            if msg.state == 'discarded':
                alpha = msg.opacity
                surf  = pygame.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
                pygame.draw.circle(surf, (*color, alpha), (r + 1, r + 1), r)
                self.screen.blit(surf, (pos[0] - r - 1, pos[1] - r - 1))
                d  = r - 4
                ca = tuple(int(c * alpha / 255) for c in C_TEXT)
                pygame.draw.line(self.screen, ca, (pos[0]-d, pos[1]-d), (pos[0]+d, pos[1]+d), 2)
                pygame.draw.line(self.screen, ca, (pos[0]+d, pos[1]-d), (pos[0]-d, pos[1]+d), 2)
            else:
                pygame.draw.circle(self.screen, color, pos, r)
                pygame.draw.circle(self.screen, blend(color, (255, 255, 255), 0.3), pos, r, 2)
                if msg.value is not None:
                    fnt = self._node_font(max(11, r - 2))
                    lbl = fnt.render(str(msg.value), True, C_TEXT)
                    self.screen.blit(lbl, lbl.get_rect(center=pos))

    # ── Nodes ──────────────────────────────────────────────────────────────────
    def _draw_nodes(self, sim):
        _, _, fsz = ring_sizes(sim.n)
        fnt = self._node_font(fsz)
        for node in sim.nodes:
            color = node.current_color()
            pos   = node.pos
            r     = node.r

            if node.state == 'leader':
                for gr, ga in ((r + 12, 0.55), (r + 7, 0.30)):
                    pygame.draw.circle(self.screen, blend(C_NODE_LEADER, C_BG, 1 - ga), pos, gr)

            pygame.draw.circle(self.screen, color, pos, r)
            border = blend(color, (255, 255, 255), 0.25) if node.is_initiator else C_BORDER
            pygame.draw.circle(self.screen, border, pos, r, 2)

            lbl = fnt.render(str(node.uid), True, C_TEXT)
            self.screen.blit(lbl, lbl.get_rect(center=pos))

            bc      = node.box_center
            line_h  = self.f_sm.size('A')[1] + 2
            label_y = bc[1]
            if sim.algorithm == 'le_lann':
                s = self.f_sm.render(f"max_id:{node.max_seen}", True, C_TEXT_DIM)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            elif sim.algorithm == 'hs':
                ph_col = C_TEXT_DIM if not node.hs_active else C_NODE_DEF
                s = self.f_sm.render(f"ph:{node.hs_phase}", True, ph_col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            elif sim.algorithm == 'franklin':
                ph_col = C_TEXT_DIM if not node.fr_active else C_NODE_DEF
                s = self.f_sm.render(f"ph:{node.fr_phase}", True, ph_col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            elif sim.algorithm == 'peterson':
                col = C_TEXT_DIM if not node.pet_active else C_NODE_DEF
                s = self.f_sm.render(f"tid:{node.pet_tid}", True, col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
                if node.pet_active and node.pet_ntid != -1:
                    s = self.f_sm.render(f"ntid:{node.pet_ntid}", True, col)
                    self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                    label_y += line_h
            elif sim.algorithm == 'dkr':
                col = C_TEXT_DIM if node.dkr_state == 'passive' else C_NODE_DEF
                s = self.f_sm.render(f"max:{node.dkr_max}", True, col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
                s = self.f_sm.render(f"{node.dkr_state[0]}{node.dkr_phase}", True, col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            elif sim.algorithm == 'itai_rodeh':
                ph_col = C_TEXT_DIM if not node.ir_active else C_NODE_DEF
                s = self.f_sm.render(f"r:{node.ir_round}", True, ph_col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            elif sim.algorithm == 'krs':
                if node.krs_status != 'passive':
                    st_col = C_NODE_LEADER if node.krs_status == 'elected' else C_NODE_DEF
                    s = self.f_sm.render(f"st:{node.krs_status}", True, st_col)
                    self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                    label_y += line_h
            elif sim.algorithm == 'hp':
                col = C_TEXT_DIM if node.dominated else C_NODE_DEF
                s = self.f_sm.render(f"fv:{node.hp_fwd_id}", True, col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
                s = self.f_sm.render(f"fr:{node.hp_fwd_rnd}", True, col)
                self.screen.blit(s, s.get_rect(center=(bc[0], label_y)))
                label_y += line_h
            if node.pending is not None:
                col = C_TEXT_GOLD if node.state == 'leader' else C_TEXT
                s = self.f_sm.render(str(node.pending), True, col)
                r2 = s.get_rect(center=(bc[0], label_y))
                self.screen.blit(s, r2)
                if node.pending_struck:
                    mid_y = r2.centery
                    pygame.draw.line(self.screen, col,
                                     (r2.left, mid_y), (r2.right, mid_y), 2)

            if node.state == 'leader':
                crown = self.f_sm.render('[LEADER]', True, C_NODE_LEADER)
                self.screen.blit(crown, (pos[0] - crown.get_width() // 2, pos[1] - r - 36))

        # Refresh hit areas for click detection
        self._node_hit_areas = [(int(node.x), int(node.y), node.r, node.idx, node.uid)
                                for node in sim.nodes]

    # ── Resize popup ────────────────────────────────────────────────────────────
    def _draw_resize_popup(self, sim):
        if self._resize_popup_anchor is None:
            return
        cx, cy, nr, node_idx, _uid = self._resize_popup_anchor
        # Position popup below the node
        pw, ph = 148, 32
        px = cx - pw // 2
        py = cy + nr + 10
        # Clamp inside ring area
        ring_right = layout.W - layout.LOG_W - 4
        px = max(4, min(ring_right - pw, px))
        py = max(4, min(layout.H - ph - 4, py))

        # Background
        panel = pygame.Rect(px, py, pw, ph)
        pygame.draw.rect(self.screen, C_PANEL, panel, border_radius=6)
        pygame.draw.rect(self.screen, C_BORDER, panel, 1, border_radius=6)

        # Label
        lbl = self.f_sm.render('Node ID:', True, C_TEXT_DIM)
        lbl_x = px + 6
        self.screen.blit(lbl, (lbl_x, py + (ph - lbl.get_height()) // 2))

        # Text input — update rect to match current popup position each frame
        input_x = lbl_x + lbl.get_width() + 5
        input_w = pw - (input_x - px) - 6
        self.node_id_box.rect = pygame.Rect(input_x, py + 4, input_w, ph - 8)
        self.node_id_box.draw(self.screen, self.f_sm)

    # ── Algorithm picker dropdown ───────────────────────────────────────────────
    def _draw_algo_dropdown(self, sim):
        lh    = 22
        pad   = 8
        dot_x = 12   # x offset for indicator dot
        txt_x = 22   # x offset for name text

        names   = [ALGO_NAMES[k] for k in ALGO_CYCLE]
        panel_w = max(self.f_sm.size(n)[0] for n in names) + txt_x + pad
        panel_h = len(ALGO_CYCLE) * lh + pad * 2

        x = 18
        y = self._algo_title_rect.bottom + 4
        panel_rect = pygame.Rect(x, y, panel_w, panel_h)

        pygame.draw.rect(self.screen, C_PANEL,  panel_rect, border_radius=4)
        pygame.draw.rect(self.screen, C_BORDER, panel_rect, 1, border_radius=4)

        self._algo_dropdown_rects = []
        iy = y + pad
        for key in ALGO_CYCLE:
            name     = ALGO_NAMES[key]
            row_rect = pygame.Rect(x, iy, panel_w, lh)
            self._algo_dropdown_rects.append((key, row_rect))

            if key == self._algo_hovered_key:
                pygame.draw.rect(self.screen,
                                 blend(C_NODE_DEF, C_PANEL, 0.25),
                                 row_rect, border_radius=3)

            if key == sim.algorithm:
                col = C_TEXT_GOLD
                pygame.draw.circle(self.screen, C_TEXT_GOLD,
                                   (x + dot_x, iy + lh // 2), 3)
            elif key == self._algo_hovered_key:
                col = C_TEXT
            else:
                col = C_TEXT_DIM

            surf = self.f_sm.render(name, True, col)
            self.screen.blit(surf, (x + txt_x, iy + (lh - surf.get_height()) // 2))
            iy += lh

    # ── HUD ────────────────────────────────────────────────────────────────────
    def _draw_hud(self, sim):
        algo_label = ALGO_NAMES[sim.algorithm]
        mpos = pygame.mouse.get_pos()
        title_hovered = (self._algo_title_rect is not None and
                         self._algo_title_rect.collidepoint(mpos))
        title_col = C_TEXT_GOLD if (title_hovered or self._algo_dropdown_open) else C_TEXT
        title      = self.f_title.render(algo_label, True, title_col)
        title_y    = 8
        self.screen.blit(title, (18, title_y))
        # Draw small down-arrow chevron to the right of the title
        tw, th = title.get_width(), title.get_height()
        ax = 18 + tw + 8
        ay = title_y + th // 2
        tri = [(ax, ay - 4), (ax + 8, ay - 4), (ax + 4, ay + 3)]
        pygame.draw.polygon(self.screen, title_col, tri)
        self._algo_title_rect = pygame.Rect(18, title_y, tw + 20, th)

        # Help (?) button to the right of the dropdown chevron
        qx = 18 + tw + 28
        help_hovered = (self._help_btn_rect is not None and
                        self._help_btn_rect.collidepoint(mpos))
        qcol = C_TEXT_GOLD if (self._help_popup_open or help_hovered) else C_TEXT_DIM
        q_surf = self.f_med.render('(?)', True, qcol)
        self.screen.blit(q_surf, (qx, title_y + 2))
        self._help_btn_rect = pygame.Rect(qx, title_y, q_surf.get_width(), th)

        complexity = COMPLEXITY[(sim.algorithm, sim.scenario)]
        sub_text   = complexity if sim.algorithm in ('le_lann', 'itai_rodeh') \
                     else f"{SCENARIO_NAMES[sim.scenario]}  —  {complexity}"
        subtitle   = self.f_sm.render(sub_text, True, C_TEXT_DIM)
        subtitle_y = title_y + th + 4
        self.screen.blit(subtitle, (18, subtitle_y))

        if sim.phase == 'ready':
            status, scol = "Ready — press SPACE to start", C_TEXT_DIM
        elif sim.phase == 'done' and sim.leader:
            status, scol = f"Leader: Node {sim.leader.uid}", C_TEXT_GOLD
        elif sim.paused:
            status, scol = "PAUSED", C_TEXT_DIM
        else:
            in_flight    = sum(1 for m in sim.messages if m.state == 'traveling')
            status, scol = f"Running  ({in_flight} in transit)", C_TEXT_GREEN
        status_y = subtitle_y + subtitle.get_height() + 4
        self.screen.blit(self.f_med.render(status, True, scol), (18, status_y))

        t           = sim.elapsed
        elapsed_str = f"{int(t//60):02d}:{t%60:05.2f}"
        net_mode    = "Sync" if sim.sync else "Async"
        line = (f"Msgs: {sim.stats['created']}"
                f"    Time: {elapsed_str}"
                f"    {net_mode}")
        self.screen.blit(self.f_sm.render(line, True, C_TEXT), (18, layout.H - 30))

        # Input boxes row
        BOX_H  = 22
        ROW_Y  = layout.H - 65
        GAP    = 14
        x      = 18
        boxes = [("Seed:",  self.seed_box),
                 ("n:",    self.n_box),
                 ("Initiators:", self.init_box),
                 ("Speed:", self.speed_box)]
        if sim.algorithm == 'itai_rodeh':
            boxes.append(("Max:", self.range_box))
        for label, box in boxes:
            lbl = self.f_sm.render(label, True, C_TEXT_DIM)
            self.screen.blit(lbl, (x, ROW_Y + (BOX_H - lbl.get_height()) // 2))
            x += lbl.get_width() + 4
            box.rect.x = x
            box.rect.y = ROW_Y
            box.rect.h = BOX_H
            box.draw(self.screen, self.f_sm)
            x += box.rect.w + GAP

        # Draw last so the dropdown panel covers all HUD text beneath it
        if self._algo_dropdown_open:
            self._draw_algo_dropdown(sim)

    # ── Algorithm help popup ────────────────────────────────────────────────────
    def _draw_help_popup(self, sim):
        summary = ALGO_SUMMARIES.get(sim.algorithm, '')
        pad     = 12
        max_w   = 320
        lh      = self.f_sm.get_height() + 3

        # Word-wrap the summary text
        lines = []
        for word in summary.split():
            if lines and self.f_sm.size(lines[-1] + ' ' + word)[0] <= max_w - pad * 2:
                lines[-1] += ' ' + word
            else:
                lines.append(word)

        popup_w = max_w
        popup_h = len(lines) * lh + pad * 2
        px      = 18
        py      = (self._help_btn_rect.bottom + 6) if self._help_btn_rect else 40
        self._help_popup_rect = pygame.Rect(px, py, popup_w, popup_h)

        pygame.draw.rect(self.screen, C_PANEL,  self._help_popup_rect, border_radius=6)
        pygame.draw.rect(self.screen, C_BORDER, self._help_popup_rect, 1, border_radius=6)

        ty = py + pad
        for line in lines:
            surf = self.f_sm.render(line, True, C_TEXT)
            self.screen.blit(surf, (px + pad, ty))
            ty += lh

    # ── Right panel (pseudocode + controls) ────────────────────────────────────
    def _draw_right_panel(self, sim):
        px = layout.W - layout.LOG_W
        py = 10
        ph = layout.H - 20
        pw = layout.LOG_W - 4
        ix = px + 8

        panel = pygame.Rect(px - 6, py, pw, ph)
        pygame.draw.rect(self.screen, C_PANEL,  panel, border_radius=6)
        pygame.draw.rect(self.screen, C_BORDER, panel, 1, border_radius=6)

        # Resize handle — highlight the left edge when hovering / dragging
        handle_x = px - 6
        if self._resize_dragging or pygame.Rect(handle_x, py, 8, ph).collidepoint(
                pygame.mouse.get_pos()):
            pygame.draw.line(self.screen, C_BORDER,
                             (handle_x + 2, py + 20), (handle_x + 2, py + ph - 20), 2)

        # ── Pseudocode ──
        med_h = self.f_med.get_height()
        _HDR_H = med_h + 10   # header height used for all three sections
        hdr = self.f_med.render("Pseudocode", True, C_TEXT)
        self.screen.blit(hdr, (ix, py + 6))
        pseudo_sep_y = py + 6 + med_h + 6
        pygame.draw.line(self.screen, C_BORDER,
                         (px - 2, pseudo_sep_y), (px + pw - 6, pseudo_sep_y), 1)

        hl          = sim.highlight
        active_line = hl['line'] if hl else None

        PSEUDO_LINES = MODULES[sim.algorithm].PSEUDO_LINES
        lh   = self._lh
        ind  = 10
        SB_W = 7
        HSB_H = 9   # horizontal scrollbar height

        # Measure total pseudocode content (height and width)
        pseudo_content_h = sum(lh // 2 if not text else lh
                               for _, _, text in PSEUDO_LINES)
        self._pseudo_content_h = pseudo_content_h

        sb_x        = px + pw - SB_W - 8
        text_area_w = sb_x - ix

        pseudo_content_w = max(
            (level * ind + self.f_sm.size(text)[0] for _, level, text in PSEUDO_LINES if text),
            default=0)
        self._pseudo_hcontent_w = pseudo_content_w

        # ── Section separators (resizable) ──
        _CTRL_HDR_H  = _HDR_H
        _CTRL_SB_H   = 9
        _HIST_HDR_H  = _HDR_H
        panel_bottom    = py + ph - 6
        pseudo_area_top = pseudo_sep_y + 4
        content_h       = panel_bottom - pseudo_area_top

        if self._sep_ctrl_frac is None or self._sep_hist_frac is None:
            ctrl_h   = _CTRL_HDR_H + 4 * lh + _CTRL_SB_H
            hist_h   = _HIST_HDR_H + 3 * 2 * lh
            pseudo_h = max(3 * lh + HSB_H + 2, content_h - ctrl_h - hist_h)
            self._sep_ctrl_frac = pseudo_h / max(1, content_h)
            self._sep_hist_frac = (pseudo_h + ctrl_h) / max(1, content_h)

        _ctrl_min = _CTRL_HDR_H + lh + _CTRL_SB_H
        self._sep_ctrl_frac = max(
            (3 * lh + HSB_H + 2) / max(1, content_h),
            min(1.0 - (_ctrl_min) / max(1, content_h), self._sep_ctrl_frac))
        sep_ctrl_y = pseudo_area_top + int(self._sep_ctrl_frac * content_h)

        self._sep_hist_frac = max(
            (sep_ctrl_y - pseudo_area_top + _ctrl_min) / max(1, content_h),
            min(1.0, self._sep_hist_frac))
        sep_hist_y = pseudo_area_top + int(self._sep_hist_frac * content_h)

        self._sep_ctrl_y_abs = sep_ctrl_y
        self._sep_hist_y_abs = sep_hist_y

        pseudo_max_h     = max(3 * lh, sep_ctrl_y - pseudo_area_top - HSB_H - 2)
        pseudo_display_h = min(pseudo_content_h, pseudo_max_h)

        self._pseudo_area_rect = pygame.Rect(px - 6, pseudo_area_top, pw,
                                             sep_ctrl_y - pseudo_area_top)

        # Vertical scrollbar geometry
        if pseudo_content_h > pseudo_max_h:
            max_ps = pseudo_content_h - pseudo_max_h
            self.pseudo_scroll = max(0, min(self.pseudo_scroll, max_ps))
            thumb_h = max(20, pseudo_max_h * pseudo_max_h // pseudo_content_h)
            thumb_y = pseudo_area_top + int(
                (pseudo_max_h - thumb_h) * self.pseudo_scroll / max_ps)
            self._pseudo_track_rect = pygame.Rect(sb_x, pseudo_area_top, SB_W, pseudo_max_h)
            self._pseudo_thumb_rect = pygame.Rect(sb_x, thumb_y, SB_W, thumb_h)
        else:
            self.pseudo_scroll      = 0
            self._pseudo_track_rect = None
            self._pseudo_thumb_rect = None

        # Horizontal scrollbar geometry
        max_hs = max(0, pseudo_content_w - text_area_w)
        self.pseudo_hscroll = max(0, min(self.pseudo_hscroll, max_hs))
        hscroll_y = sep_ctrl_y - HSB_H
        if max_hs > 0:
            hthumb_w = max(20, text_area_w * text_area_w // pseudo_content_w)
            hthumb_x = ix + int((text_area_w - hthumb_w) * self.pseudo_hscroll / max_hs)
            self._pseudo_htrack_rect = pygame.Rect(ix, hscroll_y, text_area_w, HSB_H)
            self._pseudo_hthumb_rect = pygame.Rect(hthumb_x, hscroll_y, hthumb_w, HSB_H)
        else:
            self._pseudo_htrack_rect = None
            self._pseudo_hthumb_rect = None

        # Pass 1 — highlight bars and triangles (vertically clipped, full panel width)
        self.screen.set_clip(pygame.Rect(px - 6, pseudo_area_top, pw, pseudo_display_h))
        iy         = pseudo_area_top - self.pseudo_scroll
        first_hl_y = None
        for key, _level, text in PSEUDO_LINES:
            if not text:
                iy += lh // 2
                continue
            if key is not None and key == active_line:
                bar = pygame.Rect(px - 3, iy - 1, pw - 2, lh)
                pygame.draw.rect(self.screen, blend(_LINE_COLS[key], C_BG, 0.82),
                                 bar, border_radius=3)
                cy_tri  = iy + lh // 2
                tri_pts = [(px - 1, cy_tri - 4), (px - 1, cy_tri + 4), (px + 5, cy_tri)]
                pygame.draw.polygon(self.screen, _LINE_COLS[key], tri_pts)
                if first_hl_y is None:
                    first_hl_y = iy
            iy += lh

        # Pass 2 — text with horizontal scroll (clipped to text area)
        self.screen.set_clip(pygame.Rect(ix, pseudo_area_top, text_area_w, pseudo_display_h))
        iy = pseudo_area_top - self.pseudo_scroll
        for key, level, text in PSEUDO_LINES:
            if not text:
                iy += lh // 2
                continue
            is_active = (key is not None and key == active_line)
            col = _LINE_COLS.get(key, C_TEXT_DIM) if is_active else \
                  (C_TEXT if key is None else C_TEXT_DIM)
            self.screen.blit(self.f_sm.render(text, True, col),
                             (ix + level * ind - self.pseudo_hscroll, iy))
            iy += lh

        self.screen.set_clip(None)

        # Node label (anchored to right, drawn after clip is released)
        if hl and hl['node'] and first_hl_y is not None:
            node     = hl['node']
            node_lbl = self.f_sm.render(f"Node {node.uid}", True, _LINE_COLS[active_line])
            self.screen.blit(node_lbl,
                             (px + pw - node_lbl.get_width() - SB_W - 12, first_hl_y))

        # Vertical scrollbar
        if self._pseudo_thumb_rect:
            pygame.draw.rect(self.screen, C_BORDER,
                             self._pseudo_track_rect, border_radius=3)
            thumb_col = C_TEXT if self._pseudo_dragging else C_TEXT_DIM
            pygame.draw.rect(self.screen, thumb_col,
                             self._pseudo_thumb_rect, border_radius=3)

        # Horizontal scrollbar
        if self._pseudo_hthumb_rect:
            pygame.draw.rect(self.screen, C_BORDER,
                             self._pseudo_htrack_rect, border_radius=3)
            hthumb_col = C_TEXT if self._pseudo_hdragging else C_TEXT_DIM
            pygame.draw.rect(self.screen, hthumb_col,
                             self._pseudo_hthumb_rect, border_radius=3)

        # ── Controls ──
        sep_col = C_TEXT if self._sep_ctrl_dragging else C_BORDER
        pygame.draw.line(self.screen, sep_col,
                         (px - 2, sep_ctrl_y), (px + pw - 6, sep_ctrl_y), 1)
        self.screen.blit(self.f_med.render("Controls", True, C_TEXT), (ix, sep_ctrl_y + 6))

        CONTROLS = [
            ("SPACE",   "start / pause"),
            ("R",       "reset"),
            ("←/→",     "switch algorithm"),
            ("S",       "cycle scenario"),
            ("N",       "sync / async network"),
            ("UP/DOWN", "speed"),
            ("+  /  -", "add/remove node"),
            ("[  /  ]", "remove/add initiator"),
            ("Z  /  X", "zoom in / out"),
            ("Scroll",  "zoom in / out"),
            ("Seed",    "type + Enter to apply"),
            ("C",       "clear history"),
            ("Q / ESC", "quit"),
        ]
        n_ctrl           = len(CONTROLS)
        self._ctrl_total = n_ctrl
        ctrl_items_top    = sep_ctrl_y + _CTRL_HDR_H
        ctrl_items_bottom = sep_hist_y - _CTRL_SB_H - 2
        ctrl_items_h      = max(0, ctrl_items_bottom - ctrl_items_top)
        ctrl_visible      = max(1, ctrl_items_h // lh)
        max_ctrl_scroll   = max(0, n_ctrl - ctrl_visible)
        self.ctrl_scroll  = max(0, min(max_ctrl_scroll, self.ctrl_scroll))
        self._ctrl_visible_count = ctrl_visible

        ctrl_sb_x = px + pw - SB_W - 8
        self._ctrl_area_rect = pygame.Rect(px - 6, ctrl_items_top, pw, ctrl_items_h)
        if n_ctrl > ctrl_visible:
            ctrl_thumb_h = max(14, ctrl_items_h * ctrl_visible // n_ctrl)
            ctrl_thumb_y = ctrl_items_top + (
                int((ctrl_items_h - ctrl_thumb_h) * self.ctrl_scroll / max_ctrl_scroll)
                if max_ctrl_scroll else 0)
            self._ctrl_track_rect = pygame.Rect(ctrl_sb_x, ctrl_items_top, SB_W, ctrl_items_h)
            self._ctrl_thumb_rect = pygame.Rect(ctrl_sb_x, ctrl_thumb_y, SB_W, ctrl_thumb_h)
        else:
            self._ctrl_track_rect = None
            self._ctrl_thumb_rect = None

        key_col_w = max(self.f_sm.size(k)[0] for k, _ in CONTROLS) + 8
        self.screen.set_clip(pygame.Rect(ix, ctrl_items_top, ctrl_sb_x - ix, ctrl_items_h))
        cy = ctrl_items_top
        for key_str, desc in CONTROLS[self.ctrl_scroll:self.ctrl_scroll + ctrl_visible]:
            inactive = (key_str == "S" and sim.algorithm in ('le_lann', 'itai_rodeh'))
            col = C_TEXT_DIM if inactive else C_TEXT
            self.screen.blit(self.f_sm.render(key_str, True, col),        (ix, cy))
            self.screen.blit(self.f_sm.render(desc,    True, C_TEXT_DIM), (ix + key_col_w, cy))
            cy += lh
        self.screen.set_clip(None)

        if self._ctrl_thumb_rect:
            pygame.draw.rect(self.screen, C_BORDER,   self._ctrl_track_rect, border_radius=3)
            ctrl_c = C_TEXT if self._ctrl_dragging else C_TEXT_DIM
            pygame.draw.rect(self.screen, ctrl_c,     self._ctrl_thumb_rect, border_radius=3)

        # ── History ──
        hist_sep_col = C_TEXT if self._sep_hist_dragging else C_BORDER
        pygame.draw.line(self.screen, hist_sep_col,
                         (px - 2, sep_hist_y), (px + pw - 6, sep_hist_y), 1)
        if self.run_log:
            self.screen.blit(self.f_med.render("History", True, C_TEXT), (ix, sep_hist_y + 6))

            hist_top    = sep_hist_y + _HIST_HDR_H
            hist_height = max(0, panel_bottom - hist_top)
            entry_h      = lh * 2
            total        = len(self.run_log)
            visible_count = max(1, hist_height // entry_h)

            max_scroll = max(0, total - visible_count)
            self.hist_scroll         = max(0, min(self.hist_scroll, max_scroll))
            self._hist_visible_count = visible_count
            self._hist_area_rect     = pygame.Rect(px - 6, hist_top, pw, hist_height)

            # Scrollbar geometry
            SB_W  = 7
            sb_x  = px + pw - SB_W - 8
            self._hist_track_rect = pygame.Rect(sb_x, hist_top, SB_W, hist_height)
            if total > visible_count:
                thumb_h = max(20, hist_height * visible_count // total)
                thumb_y = hist_top + int(
                    (hist_height - thumb_h) * self.hist_scroll / max_scroll
                ) if max_scroll else hist_top
                self._hist_thumb_rect = pygame.Rect(sb_x, thumb_y, SB_W, thumb_h)
            else:
                self._hist_thumb_rect = None

            # Draw entries (oldest first, newest at bottom)
            hy = hist_top
            for algo_name, scenario, msgs, elapsed in self.run_log[self.hist_scroll:self.hist_scroll + visible_count]:
                name_surf = self.f_sm.render(f"{algo_name}  [{SCENARIO_NAMES[scenario]}]", True, C_TEXT_DIM)
                self.screen.blit(name_surf, (ix, hy))
                detail_surf = self.f_sm.render(f"{msgs} msgs  {elapsed}", True, C_TEXT)
                self.screen.blit(detail_surf, (ix, hy + lh - 4))
                hy += entry_h

            # Draw scrollbar
            if self._hist_thumb_rect:
                pygame.draw.rect(self.screen, C_BORDER,
                                 self._hist_track_rect, border_radius=3)
                thumb_col = C_TEXT_DIM if not self._hist_dragging else C_TEXT
                pygame.draw.rect(self.screen, thumb_col,
                                 self._hist_thumb_rect, border_radius=3)
        else:
            self._hist_area_rect  = None
            self._hist_track_rect = None
            self._hist_thumb_rect = None

    # ── Scrollbar event handlers ────────────────────────────────────────────────
    def handle_mousedown(self, pos, button):
        if button != 1:
            return None
        # Help popup toggle / close
        if self._help_btn_rect and self._help_btn_rect.collidepoint(pos):
            self._help_popup_open = not self._help_popup_open
            return {'consumed': True}
        if self._help_popup_open:
            if self._help_popup_rect and not self._help_popup_rect.collidepoint(pos):
                self._help_popup_open = False
            return {'consumed': True}
        # Close resize popup on any click outside it (handled below, but also on ESC etc.)
        # Algorithm picker dropdown
        if self._algo_dropdown_open:
            for key, rect in self._algo_dropdown_rects:
                if rect.collidepoint(pos):
                    self._algo_dropdown_open  = False
                    self._algo_hovered_key    = None
                    self._algo_dropdown_rects = []
                    return {'consumed': True, 'switch_algo': key}
            # Click outside dropdown — close it
            self._algo_dropdown_open  = False
            self._algo_hovered_key    = None
            self._algo_dropdown_rects = []
            return {'consumed': True}
        if self._algo_title_rect and self._algo_title_rect.collidepoint(pos):
            self._algo_dropdown_open = True
            return {'consumed': True}
        # Node ID edit popup
        if self._resize_popup_anchor is not None:
            if self.node_id_box.rect.collidepoint(pos):
                self.node_id_box.handle_click(pos)
                return {'consumed': True}
            self._resize_popup_anchor = None
            self.node_id_box.focused = False
        # Node click → start radial drag (popup shown on mouseup if no drag)
        for (cx, cy, r, node_idx, uid) in self._node_hit_areas:
            if math.hypot(pos[0] - cx, pos[1] - cy) <= r:
                self._node_drag_active     = True
                self._node_drag_node_info  = (cx, cy, r, node_idx, uid)
                self._node_drag_start_r    = max(1.0, math.hypot(
                    pos[0] - layout.RING_CX, pos[1] - layout.RING_CY))
                self._node_drag_start_zoom = layout.ZOOM
                self._node_drag_did_move   = False
                return {'consumed': True}
        # Panel resize handle
        px = layout.W - layout.LOG_W
        if pygame.Rect(px - 6, 0, 8, layout.H).collidepoint(pos):
            self._resize_dragging         = True
            self._resize_drag_start_x     = pos[0]
            self._resize_drag_start_log_w = layout.LOG_W
            return
        # Section separator drags
        if pos[0] > px - 6:
            if self._sep_ctrl_y_abs and abs(pos[1] - self._sep_ctrl_y_abs) <= 4:
                self._sep_ctrl_dragging = True
                return
            if self._sep_hist_y_abs and abs(pos[1] - self._sep_hist_y_abs) <= 4:
                self._sep_hist_dragging = True
                return
        # Pseudocode vertical scrollbar
        if self._pseudo_thumb_rect and self._pseudo_thumb_rect.collidepoint(pos):
            self._pseudo_dragging          = True
            self._pseudo_drag_start_y      = pos[1]
            self._pseudo_drag_start_scroll = self.pseudo_scroll
        elif self._pseudo_track_rect and self._pseudo_track_rect.collidepoint(pos):
            if self._pseudo_thumb_rect and pos[1] < self._pseudo_thumb_rect.top:
                self.pseudo_scroll = max(0, self.pseudo_scroll - self._pseudo_track_rect.height)
            else:
                self.pseudo_scroll += self._pseudo_track_rect.height
        # Pseudocode horizontal scrollbar
        elif self._pseudo_hthumb_rect and self._pseudo_hthumb_rect.collidepoint(pos):
            self._pseudo_hdragging           = True
            self._pseudo_hdrag_start_x       = pos[0]
            self._pseudo_hdrag_start_hscroll = self.pseudo_hscroll
        elif self._pseudo_htrack_rect and self._pseudo_htrack_rect.collidepoint(pos):
            if self._pseudo_hthumb_rect and pos[0] < self._pseudo_hthumb_rect.left:
                self.pseudo_hscroll = max(0, self.pseudo_hscroll - self._pseudo_htrack_rect.width)
            else:
                self.pseudo_hscroll += self._pseudo_htrack_rect.width
        # Controls scrollbar
        elif self._ctrl_thumb_rect and self._ctrl_thumb_rect.collidepoint(pos):
            self._ctrl_dragging          = True
            self._ctrl_drag_start_y      = pos[1]
            self._ctrl_drag_start_scroll = self.ctrl_scroll
        elif self._ctrl_track_rect and self._ctrl_track_rect.collidepoint(pos):
            if self._ctrl_thumb_rect and pos[1] < self._ctrl_thumb_rect.top:
                self.ctrl_scroll = max(0, self.ctrl_scroll - self._ctrl_visible_count)
            else:
                self.ctrl_scroll = min(
                    max(0, self._ctrl_total - self._ctrl_visible_count),
                    self.ctrl_scroll + self._ctrl_visible_count)
        # History scrollbar
        elif self._hist_thumb_rect and self._hist_thumb_rect.collidepoint(pos):
            self._hist_dragging          = True
            self._hist_drag_start_y      = pos[1]
            self._hist_drag_start_scroll = self.hist_scroll
        elif self._hist_track_rect and self._hist_track_rect.collidepoint(pos):
            if self._hist_thumb_rect and pos[1] < self._hist_thumb_rect.top:
                self.hist_scroll = max(0, self.hist_scroll - self._hist_visible_count)
            else:
                max_scroll = max(0, len(self.run_log) - self._hist_visible_count)
                self.hist_scroll = min(max_scroll, self.hist_scroll + self._hist_visible_count)
        else:
            # Ring drag — anywhere in the left panel not claimed above or by a HUD input box
            hud_boxes = (self.seed_box, self.n_box, self.init_box,
                         self.speed_box, self.range_box)
            if (pos[0] < layout.W - layout.LOG_W
                    and not any(b.rect.collidepoint(pos) for b in hud_boxes)):
                self._ring_dragging      = True
                self._ring_drag_start    = pos
                self._ring_drag_start_cx = layout.RING_CX
                self._ring_drag_start_cy = layout.RING_CY

    def handle_mouseup(self, button):
        if button == 1:
            self._hist_dragging      = False
            self._pseudo_dragging    = False
            self._pseudo_hdragging   = False
            self._resize_dragging    = False
            self._ring_dragging      = False
            self._sep_ctrl_dragging  = False
            self._sep_hist_dragging  = False
            self._ctrl_dragging      = False
            if self._node_drag_active:
                if not self._node_drag_did_move:
                    self._resize_popup_anchor = self._node_drag_node_info
                    _cx, _cy, _r, _idx, uid = self._node_drag_node_info
                    self.node_id_box.text    = str(uid)
                    self.node_id_box.focused = True
                self._node_drag_active    = False
                self._node_drag_node_info = None
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)

    def handle_mousemotion(self, pos):
        # Node radial drag → resize ring
        if self._node_drag_active:
            cur_r = math.hypot(pos[0] - layout.RING_CX, pos[1] - layout.RING_CY)
            if cur_r > 1.0:
                layout.set_zoom(self._node_drag_start_zoom * cur_r / self._node_drag_start_r)
            if not self._node_drag_did_move:
                cx0, cy0, *_ = self._node_drag_node_info
                if math.hypot(pos[0] - cx0, pos[1] - cy0) > 5:
                    self._node_drag_did_move = True
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZEALL)
            return
        # Ring drag
        if self._ring_dragging:
            layout.RING_CX = self._ring_drag_start_cx + pos[0] - self._ring_drag_start[0]
            layout.RING_CY = self._ring_drag_start_cy + pos[1] - self._ring_drag_start[1]
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZEALL)
            return
        # Section separator drags
        if self._sep_ctrl_dragging or self._sep_hist_dragging:
            content_top = 10 + 42
            content_h   = (layout.H - 20 - 6) - content_top
            frac = (pos[1] - content_top) / max(1, content_h)
            if self._sep_ctrl_dragging:
                self._sep_ctrl_frac = frac
            else:
                self._sep_hist_frac = frac
                ctrl_min_frac = (30 + self._lh + 9) / max(1, content_h)
                if self._sep_hist_frac - self._sep_ctrl_frac < ctrl_min_frac:
                    self._sep_ctrl_frac = self._sep_hist_frac - ctrl_min_frac
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZENS)
            return
        # Panel resize
        if self._resize_dragging:
            dx = self._resize_drag_start_x - pos[0]
            layout.set_log_w(self._resize_drag_start_log_w + dx)
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZEWE)
            return
        # Update dropdown hover key
        self._algo_hovered_key = None
        for key, rect in self._algo_dropdown_rects:
            if rect.collidepoint(pos):
                self._algo_hovered_key = key
                break
        # Cursor hints
        px = layout.W - layout.LOG_W
        if pygame.Rect(px - 6, 0, 8, layout.H).collidepoint(pos):
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZEWE)
        elif (pos[0] > px - 6 and (
                (self._sep_ctrl_y_abs and abs(pos[1] - self._sep_ctrl_y_abs) <= 4) or
                (self._sep_hist_y_abs and abs(pos[1] - self._sep_hist_y_abs) <= 4))):
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_SIZENS)
        elif ((self._algo_title_rect and self._algo_title_rect.collidepoint(pos)) or
              (self._help_btn_rect and self._help_btn_rect.collidepoint(pos)) or
              self._algo_hovered_key is not None or
              (self._resize_popup_anchor is not None and self.node_id_box.rect.collidepoint(pos)) or
              any(math.hypot(pos[0]-cx, pos[1]-cy) <= r for cx, cy, r, *_ in self._node_hit_areas
                  if pos[0] < layout.W - layout.LOG_W)):
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND)
        else:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_ARROW)

        if self._pseudo_dragging and self._pseudo_track_rect and self._pseudo_thumb_rect:
            travel = self._pseudo_track_rect.height - self._pseudo_thumb_rect.height
            if travel > 0:
                max_ps = max(0, self._pseudo_content_h - self._pseudo_track_rect.height)
                dy = pos[1] - self._pseudo_drag_start_y
                self.pseudo_scroll = max(0, min(max_ps,
                    self._pseudo_drag_start_scroll + round(dy / travel * max_ps)))
        elif self._pseudo_hdragging and self._pseudo_htrack_rect and self._pseudo_hthumb_rect:
            travel = self._pseudo_htrack_rect.width - self._pseudo_hthumb_rect.width
            if travel > 0:
                max_hs = max(0, self._pseudo_hcontent_w - self._pseudo_htrack_rect.width)
                dx = pos[0] - self._pseudo_hdrag_start_x
                self.pseudo_hscroll = max(0, min(max_hs,
                    self._pseudo_hdrag_start_hscroll + round(dx / travel * max_hs)))
        elif self._ctrl_dragging and self._ctrl_track_rect and self._ctrl_thumb_rect:
            travel = self._ctrl_track_rect.height - self._ctrl_thumb_rect.height
            if travel > 0:
                max_scroll = max(0, self._ctrl_total - self._ctrl_visible_count)
                dy = pos[1] - self._ctrl_drag_start_y
                self.ctrl_scroll = max(0, min(max_scroll,
                    self._ctrl_drag_start_scroll + round(dy / travel * max_scroll)))
        elif self._hist_dragging and self._hist_track_rect and self._hist_thumb_rect:
            travel = self._hist_track_rect.height - self._hist_thumb_rect.height
            if travel > 0:
                max_scroll = max(0, len(self.run_log) - self._hist_visible_count)
                dy = pos[1] - self._hist_drag_start_y
                self.hist_scroll = max(0, min(max_scroll,
                    self._hist_drag_start_scroll + round(dy / travel * max_scroll)))

    def handle_wheel(self, pos, dy):
        """Scroll pseudocode or history if cursor is over them. Returns True if consumed."""
        if self._pseudo_area_rect and self._pseudo_area_rect.collidepoint(pos):
            if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                if self._pseudo_htrack_rect:
                    max_hs = max(0, self._pseudo_hcontent_w - self._pseudo_htrack_rect.width)
                    self.pseudo_hscroll = max(0, min(max_hs,
                        self.pseudo_hscroll - dy * self._lh))
            elif self._pseudo_track_rect:
                max_ps = max(0, self._pseudo_content_h - self._pseudo_track_rect.height)
                self.pseudo_scroll = max(0, min(max_ps,
                    self.pseudo_scroll - dy * self._lh))
            return True
        if self._ctrl_area_rect and self._ctrl_area_rect.collidepoint(pos):
            max_scroll = max(0, self._ctrl_total - self._ctrl_visible_count)
            self.ctrl_scroll = max(0, min(max_scroll, self.ctrl_scroll - dy))
            return True
        if self._hist_area_rect and self._hist_area_rect.collidepoint(pos):
            max_scroll = max(0, len(self.run_log) - self._hist_visible_count)
            self.hist_scroll = max(0, min(max_scroll, self.hist_scroll - dy))
            return True
        return False
