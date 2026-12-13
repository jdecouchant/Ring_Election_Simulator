#!/usr/bin/env python3
"""
Ring Leader Election Algorithm Visualizer

Usage:
    python ring_election.py [N]    N = number of processes (3-99, default 6)

Controls:
    SPACE         start / pause / resume
    R             reset with new random IDs
    LEFT / RIGHT  previous / next algorithm
    S             cycle ID scenario (random / best / worst)
    N             toggle synchronous / asynchronous links
    UP / DOWN     increase / decrease speed
    + / -         add / remove a process
    [ / ]         remove / add an initiator
    Z / X         zoom in / out (also mouse wheel)
    Ctrl+= / -    font size
    C             clear the run log
    Q / ESC       close popup, or quit
"""

import pygame
import sys
import argparse
import random

import layout
from constants import ALGO_NAMES, ALGO_CYCLE, SCENARIO_CYCLE, FPS
from simulation import Simulation
from renderer import Renderer


def parse_args():
    p = argparse.ArgumentParser(description='Ring Election Algorithm Visualizer')
    p.add_argument('n', nargs='?', type=int, default=6,
                   help='Number of processes (3–99, default: 6)')
    args = p.parse_args()
    if not (3 <= args.n <= 99):
        p.error('N must be between 3 and 99')
    return args


def _make_icon():
    """32×32 icon: ring of blue nodes, one yellow (the elected leader)."""
    import math
    size = 32
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    cx, cy = size / 2, size / 2
    ring_r = 11
    node_r = 3
    n = 8
    for i in range(n):
        angle = math.tau * i / n - math.pi / 2
        x = int(cx + ring_r * math.cos(angle))
        y = int(cy + ring_r * math.sin(angle))
        color = (255, 215, 0) if i == 0 else (70, 130, 200)
        pygame.draw.circle(surf, color, (x, y), node_r)
        pygame.draw.circle(surf, (20, 20, 40), (x, y), node_r, 1)
    return surf


def main():
    args = parse_args()

    pygame.init()
    pygame.display.set_icon(_make_icon())
    screen = pygame.display.set_mode((layout.W, layout.H), pygame.RESIZABLE)
    clock = pygame.time.Clock()

    renderer    = Renderer(screen)
    seed_box    = renderer.seed_box
    n_box       = renderer.n_box
    init_box    = renderer.init_box
    speed_box   = renderer.speed_box
    range_box   = renderer.range_box
    node_id_box = renderer.node_id_box
    seed_box.text  = '0'
    range_box.text = '1'
    sim = Simulation(args.n, seed=seed_box.seed)
    pygame.display.set_caption(f'{ALGO_NAMES[sim.algorithm]}  —  N={sim.n}')
    n_box.text     = str(sim.n)
    init_box.text  = str(sim.num_initiators)
    speed_box.text = f'{sim.speed:.2g}'

    def _new_sim(**kwargs):
        """Create a new sim with current defaults, applying any overrides."""
        base = dict(n=sim.n, seed=seed_box.seed,
                    num_initiators=sim.num_initiators,
                    algorithm=sim.algorithm, scenario=sim.scenario,
                    ir_id_range=sim.ir_id_range,
                    sync=sim.sync,
                    uids=None)
        base.update(kwargs)
        s = Simulation(**base)
        s.speed = sim.speed
        pygame.display.set_caption(f'{ALGO_NAMES[s.algorithm]}  —  N={s.n}')
        if not n_box.focused:
            n_box.text = str(s.n)
        if not init_box.focused:
            init_box.text = str(s.num_initiators)
        if not speed_box.focused:
            speed_box.text = f'{s.speed:.2g}'
        if not range_box.focused:
            range_box.text = str(s.ir_id_range)
        return s

    last_log_w  = layout.LOG_W
    last_ring_c = (layout.RING_CX, layout.RING_CY)
    last_zoom   = layout.ZOOM

    while True:
        dt = clock.tick(FPS) / 1000.0
        if layout.LOG_W != last_log_w:
            last_log_w = layout.LOG_W
            sim.reposition_nodes()
        ring_c = (layout.RING_CX, layout.RING_CY)
        if ring_c != last_ring_c:
            last_ring_c = ring_c
            sim.reposition_nodes()
        if layout.ZOOM != last_zoom:
            last_zoom = layout.ZOOM
            sim.reposition_nodes()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            elif event.type == pygame.WINDOWRESIZED:
                layout.update(event.x, event.y)
                sim.reposition_nodes()

            elif event.type == pygame.MOUSEWHEEL:
                if not renderer.handle_wheel(pygame.mouse.get_pos(), event.y):
                    layout.set_zoom(layout.ZOOM + event.y * 0.1)
                    sim.reposition_nodes()

            elif event.type == pygame.MOUSEBUTTONDOWN:
                _result = renderer.handle_mousedown(event.pos, event.button)
                if event.button == 1:
                    if _result and _result.get('switch_algo'):
                        mask = [n.is_initiator for n in sim.nodes]
                        sim = _new_sim(algorithm=_result['switch_algo'], initiator_mask=mask)
                        renderer._help_popup_open = False
                    if not (_result and _result.get('consumed')):
                        seed_box.handle_click(event.pos)
                        n_box.handle_click(event.pos)
                        init_box.handle_click(event.pos)
                        speed_box.handle_click(event.pos)
                        range_box.handle_click(event.pos)
                        node_id_box.handle_click(event.pos)

            elif event.type == pygame.MOUSEBUTTONUP:
                renderer.handle_mouseup(event.button)

            elif event.type == pygame.MOUSEMOTION:
                renderer.handle_mousemotion(event.pos)

            elif event.type == pygame.KEYDOWN:
                # ── Focused text boxes ──
                if node_id_box.focused:
                    confirmed = node_id_box.handle_key(event)
                    if confirmed:
                        anchor = renderer._resize_popup_anchor
                        if anchor is not None:
                            _cx, _cy, _r, node_idx, _old_uid = anchor
                            try:
                                new_uid = int(node_id_box.text)
                                assert 1 <= new_uid <= 9999
                            except (ValueError, AssertionError):
                                new_uid = None
                            if new_uid is not None:
                                uids = [n.uid for n in sim.nodes]
                                if new_uid in uids and uids[node_idx] != new_uid:
                                    # Keep IDs unique by swapping with the node holding new_uid
                                    other_idx = uids.index(new_uid)
                                    uids[other_idx], uids[node_idx] = uids[node_idx], new_uid
                                else:
                                    uids[node_idx] = new_uid
                                mask = [n.is_initiator for n in sim.nodes]
                                sim = _new_sim(uids=uids, scenario='random',
                                               initiator_mask=mask)
                        renderer._resize_popup_anchor = None
                    elif not node_id_box.focused:
                        # ESC was pressed
                        renderer._resize_popup_anchor = None
                    continue

                if seed_box.focused:
                    if seed_box.handle_key(event):
                        sim = _new_sim()
                    continue

                if n_box.focused:
                    if n_box.handle_key(event):
                        try:
                            n_val = max(3, min(99, int(n_box.text)))
                        except ValueError:
                            n_val = sim.n
                        n_box.text = str(n_val)
                        sim = _new_sim(n=n_val)
                    continue

                if init_box.focused:
                    if init_box.handle_key(event):
                        try:
                            k_val = max(1, min(sim.n, int(init_box.text)))
                        except ValueError:
                            k_val = sim.num_initiators
                        init_box.text = str(k_val)
                        sim = _new_sim(num_initiators=k_val)
                    continue

                if speed_box.focused:
                    if speed_box.handle_key(event):
                        try:
                            spd = max(1.0, min(50.0, float(speed_box.text)))
                        except ValueError:
                            spd = sim.speed
                        sim.speed      = round(spd, 2)
                        speed_box.text = f'{sim.speed:.2g}'
                    continue

                if range_box.focused:
                    if range_box.handle_key(event):
                        try:
                            r_val = max(1, int(range_box.text))
                        except ValueError:
                            r_val = sim.ir_id_range
                        range_box.text = str(r_val)
                        sim = _new_sim(ir_id_range=r_val)
                    continue

                # ── Font size (Ctrl+= / Ctrl+-) ──
                ctrl = event.mod & pygame.KMOD_CTRL
                if ctrl and event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                    renderer.change_font_size(+2)
                    continue
                if ctrl and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    renderer.change_font_size(-2)
                    continue

                # ── Regular keys ──
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    if renderer._algo_dropdown_open:
                        renderer._algo_dropdown_open  = False
                        renderer._algo_hovered_key    = None
                        renderer._algo_dropdown_rects = []
                        continue
                    if renderer._help_popup_open:
                        renderer._help_popup_open = False
                        continue
                    if renderer._resize_popup_anchor is not None:
                        renderer._resize_popup_anchor = None
                        node_id_box.focused = False
                        continue
                    pygame.quit()
                    sys.exit()

                elif event.key == pygame.K_SPACE:
                    if sim.phase == 'ready':
                        sim.start()
                    elif sim.phase == 'running':
                        sim.paused = not sim.paused

                elif event.key == pygame.K_r:
                    seed_box.text = str(random.randint(0, 999999))
                    sim = _new_sim()

                elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    delta    = 1 if event.key == pygame.K_RIGHT else -1
                    new_algo = ALGO_CYCLE[(ALGO_CYCLE.index(sim.algorithm) + delta) % len(ALGO_CYCLE)]
                    mask     = [n.is_initiator for n in sim.nodes]
                    sim = _new_sim(algorithm=new_algo, initiator_mask=mask)

                elif event.key == pygame.K_s and sim.algorithm not in ('le_lann', 'itai_rodeh'):
                    idx  = SCENARIO_CYCLE.index(sim.scenario)
                    mask = [n.is_initiator for n in sim.nodes]
                    sim = _new_sim(scenario=SCENARIO_CYCLE[(idx + 1) % len(SCENARIO_CYCLE)],
                                   initiator_mask=mask)

                elif event.key == pygame.K_n:
                    sim.set_sync(not sim.sync)

                elif event.key == pygame.K_UP:
                    sim.speed = min(50.0, round(sim.speed + 1.0, 2))
                    if not speed_box.focused:
                        speed_box.text = f'{sim.speed:.2g}'

                elif event.key == pygame.K_DOWN:
                    sim.speed = max(1.0, round(sim.speed - 1.0, 2))
                    if not speed_box.focused:
                        speed_box.text = f'{sim.speed:.2g}'

                elif event.key == pygame.K_z:
                    layout.set_zoom(round(layout.ZOOM + 0.1, 2))
                    sim.reposition_nodes()

                elif event.key == pygame.K_x:
                    layout.set_zoom(round(layout.ZOOM - 0.1, 2))
                    sim.reposition_nodes()

                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    if sim.n < 99:
                        mask = [n.is_initiator for n in sim.nodes] + [True]
                        sim = _new_sim(n=sim.n + 1, initiator_mask=mask)

                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    if sim.n > 3:
                        mask = [n.is_initiator for n in sim.nodes[:-1]]
                        sim = _new_sim(n=sim.n - 1, initiator_mask=mask)

                elif event.key == pygame.K_RIGHTBRACKET:
                    mask = [n.is_initiator for n in sim.nodes]
                    non_inits = [i for i, v in enumerate(mask) if not v]
                    if non_inits:
                        mask[random.choice(non_inits)] = True
                        sim = _new_sim(initiator_mask=mask,
                                       uids=[n.uid for n in sim.nodes])

                elif event.key == pygame.K_LEFTBRACKET:
                    mask = [n.is_initiator for n in sim.nodes]
                    inits = [i for i, v in enumerate(mask) if v]
                    if len(inits) > 1:
                        mask[random.choice(inits)] = False
                        sim = _new_sim(initiator_mask=mask,
                                       uids=[n.uid for n in sim.nodes])

                elif event.key == pygame.K_c:
                    renderer.run_log.clear()
                    renderer.hist_scroll = 0

        sim.update(dt)
        renderer.draw(sim)


if __name__ == '__main__':
    main()
