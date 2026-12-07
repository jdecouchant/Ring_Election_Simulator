"""
Algorithm registry.

Each algorithm module exposes:
  PSEUDO_LINES          – list of (highlight_key|None, indent, text) tuples
  init_messages(sim)    – populate sim.messages at startup
  on_arrive(sim, msg)   – handle message arrival (sets msg.deferred, node flash, highlight)
  handle_deferred(sim, msg)  – execute algorithm-specific deferred actions (optional)
"""

from . import (
    alternate, bodlaender_van_leeuwen_d, bodlaender_van_leeuwen_p, chang_roberts,
    chang_roberts_bidir, dkr, franklin, higham_przytycka, hirschberg_sinclair,
    itai_rodeh, korach_rotem_santoro, le_lann, peterson, rotem_korach_santoro,
    van_leeuwen_tan,
)

MODULES = {
    'lcr':         chang_roberts,
    'le_lann':     le_lann,
    'hs':          hirschberg_sinclair,
    'franklin':    franklin,
    'franklin2':   chang_roberts_bidir,   # key kept for CLI/CSV compatibility
    'dkr':         dkr,
    'itai_rodeh':  itai_rodeh,
    'peterson':    peterson,
    'alternate':   alternate,
    'hp':          higham_przytycka,
    'rks':         rotem_korach_santoro,
    'krs':         korach_rotem_santoro,
    'vlt':         van_leeuwen_tan,
    'bodlaender_van_leeuwen_p':   bodlaender_van_leeuwen_p,
    'bodlaender_van_leeuwen_d':   bodlaender_van_leeuwen_d,
}
