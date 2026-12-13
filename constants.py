"""Immutable constants shared across all modules."""

FPS          = 60
TRAVEL_SPEED = 0.06675   # ring-edges per second at speed 1x
PAUSE_DUR          = 0.40   # seconds a message lingers at destination
ARRIVAL_SLOW_FACTOR = 0.15  # speed multiplier while any message is being processed at a node

# ── Colors ─────────────────────────────────────────────────────────────────────
C_BG            = (255, 255, 255)
C_PANEL         = (240, 242, 248)
C_BORDER        = (190, 195, 215)
C_EDGE          = (170, 175, 200)
C_ARROW         = (130, 135, 170)

C_NODE_DEF      = (110, 155, 230)
C_NODE_PASSIVE  = (160, 163, 180)
C_NODE_LEADER   = (220, 160,   0)
C_NODE_INFORMED = (230, 215,  30)   # yellow: knows election result but not leader
C_FLASH_FWD     = ( 80, 210, 130)
C_FLASH_DISC    = (200,  55,  55)

C_MSG_ACTIVE    = (150, 230, 185)
C_MSG_DISC      = (200,  55,  55)
C_MSG_LEADER    = (220, 160,   0)
C_MSG_ECHO      = (180, 150, 230)

C_TEXT          = (  0,   0,   0)
C_TEXT_DIM      = ( 90,  90,  90)
C_TEXT_GOLD     = (180, 120,   0)
C_TEXT_GREEN    = ( 30, 140,  70)
C_TEXT_RED      = (190,  45,  45)

# ── Algorithm / scenario metadata ──────────────────────────────────────────────
ALGO_NAMES     = {'lcr': 'Chang-Roberts (1979)',
                  'franklin2': 'Chang-Roberts Bidir w. Extinction',
                  'le_lann': 'Le Lann (1977)', 'hs': 'Hirschberg-Sinclair (1980)',
                  'franklin': 'Franklin (1982)',
                  'dkr': 'Dolev-Klawe-Rodeh (1982)', 'itai_rodeh': 'Itai-Rodeh (1981)',
                  'peterson': 'Peterson (1982)', 'alternate': 'Chang-Roberts Alternate',
                  'hp': 'Higham-Przytycka (1996)',
                  'rks': 'Rotem-Korach-Santoro (1981)',
                  'krs': 'Korach-Rotem-Santoro (1984)',
                  'vlt': 'van Leeuwen-Tan/Moran-Shalom-Zaks (1985)',
                  'bodlaender_van_leeuwen_p': 'Bodlaender-van Leeuwen - P (1985)',
                  'bodlaender_van_leeuwen_d': 'Bodlaender-van Leeuwen - D (1985)'}
ALGO_CYCLE     = ['le_lann', 'lcr', 'franklin2', 'alternate', 'hs', 'franklin', 'peterson', 'dkr', 'itai_rodeh', 'rks', 'krs', 'hp', 'vlt', 'bodlaender_van_leeuwen_p', 'bodlaender_van_leeuwen_d']
UNIDIRECTIONAL_ALGOS = frozenset({'le_lann', 'lcr', 'peterson', 'dkr', 'itai_rodeh', 'hp'})
BIDIRECTIONAL_ALGOS  = frozenset({'franklin2', 'alternate', 'hs', 'franklin', 'rks', 'krs', 'vlt', 'bodlaender_van_leeuwen_p', 'bodlaender_van_leeuwen_d'})
SCENARIO_NAMES = {'random': 'Random', 'best': 'Best Case', 'worst': 'Worst Case'}
SCENARIO_CYCLE = ['random', 'best', 'worst']
ALGO_SUMMARIES = {
    'le_lann':    ("Le Lann (1977). Each initiator sends its (unique) ID clockwise. Each node tracks the maximum ID it has observed, and forwards an ID if it differs from its own. Upon receiving all IDs, which occurs when a node receives its own ID when the links are FIFO, nodes check whether they have the largest ID. Msg complexity: O(n\u00b2)."),
    'lcr':        ("Chang & Roberts (1979). Each node sends its (unique) ID clockwise, and forwards a received ID only if it is larger than its own. The maximum ID completes the full ring and its originator declares itself leader in a dedicated message. Msg complexity: O(n) best, O(n log n) expected, O(n\u00b2) worst."),
    'franklin2':  ("Bidirectional Chang-Roberts (not Franklin's round-based algorithm). Every node sends its ID in both directions; a node relays an ID larger than any it has seen and drops smaller ones. The maximum ID's probe returns to its originator, which becomes leader. O(n log n) expected; O(n\u00b2) worst case."),
    'alternate':  ("A Chang-Roberts variant that alternates clockwise and counter-clockwise stages. All nodes initially send their ID clockwise. A candidate handles the ID of its stage: if it is smaller than its own, the candidate survives and sends its ID in the opposite direction; if larger, it turns passive. A vote from the next stage that arrives early is held until the candidate reaches that stage. At most about 1.44 n log n messages."),
    'hs':         ("Hirschberg & Sinclair (1980). Active nodes send probes of "
                   "exponentially growing range (1, 2, 4, \u2026) in both directions. "
                   "A probe that travels its full distance and returns as an echo "
                   "advances the node to the next round. O(n log n) worst-case."),
    'franklin':   ("Franklin (1982). Bidirectional election in rounds. Each active "
                   "node compares its ID with those of its nearest active neighbours "
                   "on both sides; it survives only if its ID is the strict local "
                   "maximum. Passive nodes relay messages. At most 2n(log n + 1) "
                   "messages."),
    'peterson':   ("Peterson (1982). Unidirectional O(n log n) algorithm. Each active "
                   "node learns the temporary IDs of its two nearest active left "
                   "neighbours and adopts the nearer one if it is the local maximum; "
                   "otherwise it becomes a relay. The node that sees its own initial "
                   "ID come round is the maximum and becomes leader. At most "
                   "2n log n + n messages."),
    'dkr':        ("Dolev, Klawe & Rodeh (1982), Algorithm B. Unidirectional. Like "
                   "Peterson's algorithm, but a second message is only sent when it "
                   "can matter, passive nodes drop second messages that cannot carry "
                   "the maximum, and a hop counter limits how far they travel. At "
                   "most 1.5 n log n + O(n) messages."),
    'itai_rodeh': ("Itai & Rodeh (1981). Probabilistic algorithm for anonymous rings. "
                   "Each node chooses a random ID each round and runs Chang-Roberts. "
                   "Collisions trigger re-election; terminates in O(n log n) expected "
                   "messages."),
    'rks':        ("Rotem, Korach & Santoro (1981). Bidirectional Chang-Roberts "
                   "with random directions: each node sends its ID in a randomly "
                   "chosen direction, and nodes relay only IDs larger than any they "
                   "have seen. The node whose ID returns to it is the leader. "
                   "O(n) best, ~0.707 n ln n expected (Bodlaender & van Leeuwen 1985), O(n\u00b2) worst."),
    'krs':        ("Korach, Rotem & Santoro (1984). Bidirectional election in stages "
                   "of Election (E) and Acknowledgment (A) messages. Candidates send E "
                   "both ways and vote for the largest of the three IDs they see; a "
                   "candidate needs both neighbours' votes to continue, and the next "
                   "stage's E acts as an implicit negative vote. A candidate whose E "
                   "returns from both sides is elected. At most 1.89 n log n + O(n) "
                   "messages."),
    'hp':         ("Higham & Przytycka (1996), LE.BASIC. Unidirectional. Envelopes "
                   "carry a label and a round; when an envelope meets the last envelope "
                   "a node forwarded in the same round, it is destroyed if its label is "
                   "larger (odd rounds) or smaller (even rounds), and otherwise promoted "
                   "to the next round. Elects a leader, not necessarily the maximum. "
                   "About 1.44 n log n messages."),
    'vlt':        ("van Leeuwen & Tan / Moran, Shalom & Zaks (1985). Bidirectional ring "
                   "election. Local minima become active; they send a probe carrying the "
                   "larger neighbor's ID toward the smaller side. Probes are relayed, "
                   "stop at larger IDs, or trigger new active phases when they collide "
                   "with smaller ones. "
                   "Uses at most 1.44 N log N + O(N) messages in the worst case."),
    'bodlaender_van_leeuwen_p':  ("Bodlaender-van Leeuwen P (1985). Re-presentation of Rotem-Korach-Santoro (1981) "
                   "with a tighter expected-case analysis (same protocol as rks). Each node "
                   "randomly chooses one direction (CW or CCW with prob \u00bd) and sends "
                   "its ID as a probe. A probe is relayed as long as it exceeds the "
                   "local MAX; the originator declares itself leader when its probe "
                   "completes the full circuit. "
                   "Expected ~0.707 n ln n + O(n); worst case O(n\u00b2)."),
    'bodlaender_van_leeuwen_d':  ("Bodlaender-van Leeuwen D (1985). Deterministic bidirectional election. "
                   "Stage 1* (2n messages): each node broadcasts its ID to both "
                   "neighbours; local maxima (peaks) each send a probe toward their "
                   "smaller neighbour. Stage 2*: probes compete via Chang-Roberts; "
                   "the global maximum's probe completes the ring and its originator "
                   "becomes leader. "
                   "Exact average 0.707 n ln n + O(n); worst case O(n^2)."),
}

COMPLEXITY     = {
    ('lcr',      'best'):      'O(n)',
    ('lcr',      'worst'):     'O(n\u00b2)',
    ('lcr',      'random'):    'O(n log n) expected',
    ('le_lann',  'best'):      'O(n\u00b2)',
    ('le_lann',  'worst'):     'O(n\u00b2)',
    ('le_lann',  'random'):    'O(n\u00b2)',
    ('hs',       'best'):      'O(n)',
    ('hs',       'worst'):     'O(n log n)',
    ('hs',       'random'):    'O(n log n)',
    ('franklin', 'best'):      'O(n)',
    ('franklin', 'worst'):     'O(n log n)',
    ('franklin', 'random'):    'O(n log n)',
    ('franklin2', 'best'):     'O(n log n)',
    ('franklin2', 'worst'):    'O(n\u00b2)',
    ('franklin2', 'random'):   'O(n log n) expected',
    ('dkr',         'best'):      'O(n)',
    ('dkr',         'worst'):     '1.5 n log n + O(n)',
    ('dkr',         'random'):    'O(n log n)',
    ('peterson',    'best'):      'O(n)',
    ('peterson',    'worst'):     'O(n log n)',
    ('peterson',    'random'):    'O(n log n)',
    ('itai_rodeh',  'best'):      'O(n log n) expected',
    ('itai_rodeh',  'worst'):     'O(n log n) expected',
    ('itai_rodeh',  'random'):    'O(n log n) expected',
    ('alternate',   'best'):      'O(n)',
    ('alternate',   'worst'):     '1.44 n log n + O(n)',
    ('alternate',   'random'):    'O(n log n)',
    ('hp',          'best'):      'O(n)',
    ('hp',          'worst'):     '1.44 n log n + O(n)',
    ('hp',          'random'):    'O(n log n)',
    ('rks',         'best'):      'O(n)',
    ('rks',         'worst'):     'O(n\u00b2)',
    ('rks',         'random'):    'O(n log n) expected',
    ('krs',         'best'):      'O(n)',
    ('krs',         'worst'):     '1.89 n log n + O(n)',
    ('krs',         'random'):    'O(n log n)',
    ('vlt',         'best'):      'O(n)',
    ('vlt',         'worst'):     '1.44 n log n + O(n)',
    ('vlt',         'random'):    '1.44 n log n + O(n)',
    ('bodlaender_van_leeuwen_p',   'best'):      'O(n)',
    ('bodlaender_van_leeuwen_p',   'worst'):     'O(n^2)',
    ('bodlaender_van_leeuwen_p',   'random'):    '0.707 n ln n + O(n) expected',
    ('bodlaender_van_leeuwen_d',   'best'):      'O(n)',
    ('bodlaender_van_leeuwen_d',   'worst'):     'O(n^2)',
    ('bodlaender_van_leeuwen_d',   'random'):    '0.707 n ln n + O(n)',
}
