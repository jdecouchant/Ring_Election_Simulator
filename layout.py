"""
Mutable window geometry globals.

Import this module (not individual names) so all readers share the same
live object: `import layout; layout.W`.
Calling `layout.update(w, h)` after a WINDOWRESIZED event updates W, H,
RING_CX, and RING_CY in place, and every module sees the new values
on its next attribute access.
"""

LOG_W     = 305    # right panel width (resizable)
LOG_W_MIN = 180
LOG_W_MAX = 800
WIN_MIN_W = 700
WIN_MIN_H = 480

W       = 1150
H       = 850
RING_CX = (W - LOG_W) // 2
RING_CY = H // 2 + 10
ZOOM    = 1.0


def update(w, h):
    global W, H, RING_CX, RING_CY
    W, H    = max(w, WIN_MIN_W), max(h, WIN_MIN_H)
    RING_CX = (W - LOG_W) // 2
    RING_CY = H // 2 + 10


def set_zoom(z):
    global ZOOM
    ZOOM = max(0.4, min(2.5, z))


def set_log_w(w):
    global LOG_W, RING_CX
    LOG_W   = max(LOG_W_MIN, min(LOG_W_MAX, w))
    RING_CX = (W - LOG_W) // 2
