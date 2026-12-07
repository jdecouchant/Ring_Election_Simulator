"""Pure utility functions with no local dependencies."""

import math
import pygame


def lerp(a, b, t):
    return a + (b - a) * t


def blend(c1, c2, t):
    return tuple(int(lerp(c1[i], c2[i], t)) for i in range(3))


def draw_arrowhead(surf, color, tip, dx, dy, size=9):
    """Draw a small filled arrowhead at *tip* pointing in direction (dx, dy)."""
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    b1 = (tip[0] - ux * size + px * size * 0.45,
          tip[1] - uy * size + py * size * 0.45)
    b2 = (tip[0] - ux * size - px * size * 0.45,
          tip[1] - uy * size - py * size * 0.45)
    pygame.draw.polygon(surf, color, [tip, b1, b2])


def ring_sizes(n):
    """Return (ring_radius, node_radius, font_size) tuned for N nodes and zoom."""
    import layout
    z = layout.ZOOM
    if n <= 6:
        rr, nr, fs = 265, 30, 20
    elif n <= 9:
        rr, nr, fs = 285, 26, 18
    elif n <= 12:
        rr, nr, fs = 300, 22, 15
    elif n <= 20:
        rr, nr, fs = 315, 18, 13
    elif n <= 35:
        rr, nr, fs = 330, 14, 11
    else:
        rr, nr, fs = 345, 11, 9
    return int(rr * z), int(nr * z), max(8, int(fs * z))
