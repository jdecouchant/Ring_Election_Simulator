# Ring Leader Election Animations

Interactive visualizer and benchmark for classic leader election algorithms on
ring networks. Every algorithm runs as a message-passing simulation: messages
travel along the links, nodes flash on arrival, and the matching pseudocode
line is highlighted as each node acts.

![Hirschberg-Sinclair election running on a ring of 10 nodes](docs/screenshot.png)

It was written as teaching material for distributed algorithms courses:
students can watch an algorithm step by step, try the best-case and
worst-case ID arrangements, and compare message complexities measured on
simulated runs with the bounds from the literature.

> **Disclaimer:** the correctness of these implementations is not guaranteed.
> They were written for teaching and may differ from the original papers or
> contain errors. Check against the original publications before relying on
> them, and please open an issue if you find a mistake.

## Algorithms

| Key | Algorithm | Ring |
|-----|-----------|------|
| `le_lann` | Le Lann (1977) | unidirectional |
| `lcr` | Chang-Roberts (1979) | unidirectional |
| `franklin2` | Chang-Roberts, bidirectional with extinction | bidirectional |
| `alternate` | Chang-Roberts, alternating directions | bidirectional |
| `hs` | Hirschberg-Sinclair (1980) | bidirectional |
| `rks` | Rotem-Korach-Santoro (1981) | bidirectional |
| `itai_rodeh` | Itai-Rodeh (1981), anonymous ring | unidirectional |
| `franklin` | Franklin (1982) | bidirectional |
| `peterson` | Peterson (1982) | unidirectional |
| `dkr` | Dolev-Klawe-Rodeh (1982) | unidirectional |
| `krs` | Korach-Rotem-Santoro (1984) | bidirectional |
| `vlt` | van Leeuwen-Tan / Moran-Shalom-Zaks (1985) | bidirectional |
| `bodlaender_van_leeuwen_p` | Bodlaender-van Leeuwen, variant P (1985; same protocol as `rks`) | bidirectional |
| `bodlaender_van_leeuwen_d` | Bodlaender-van Leeuwen, variant D (1985) | bidirectional |
| `hp` | Higham-Przytycka (1996) | unidirectional |

Implementations live in [`algorithms/`](algorithms/), one module per algorithm.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Visualizer

```bash
python ring_election.py [N]     # N = number of processes, 3-99 (default 6)
```

| Key | Action |
|-----|--------|
| `Space` | start / pause / resume |
| `R` | reset with new random IDs |
| `←` / `→` | previous / next algorithm |
| `S` | cycle ID arrangement (random / best case / worst case) |
| `N` | toggle synchronous / asynchronous links |
| `↑` / `↓` | increase / decrease speed |
| `+` / `-` | add / remove a process |
| `[` / `]` | remove / add an initiator |
| `Z` / `X`, mouse wheel | zoom in / out |
| `Ctrl` + `=` / `-` | font size |
| `C` | clear the run log |
| `Q` / `Esc` | close popup, or quit |

With the mouse you can pick an algorithm from the list, click a node to
change its ID, and type values (seed, ring size, number of initiators, speed)
into the fields of the control panel, then press `Enter` to apply them.
Using the same seed gives the same run again.

## Studying an algorithm

1. Pick an algorithm and a small ring (6 to 8 nodes), and step through a run
   at low speed while following the highlighted pseudocode.
2. Press `S` to switch to the best-case and worst-case ID arrangements, and
   compare the message counts with the complexity shown on screen.
3. Press `N` to make link delays random: asynchronous runs can behave very
   differently from synchronous ones.
4. Read the module in `algorithms/`: each file starts with a description of
   the algorithm and a reference to the paper it comes from.
5. Use `benchmark.py` to measure how the message count grows with ring size.

## Benchmark

`benchmark.py` runs the algorithms headless over many seeds and ring sizes,
and records message count, bits on the wire and latency. It writes CSVs and
plots to `benchmark_results/`.

```bash
python benchmark.py
python benchmark.py --sizes 5 10 20 50 100 --reps 30
python benchmark.py --algorithms lcr hs franklin peterson --reps 50
python benchmark.py --help
```

## Tests

```bash
pytest
```

## Building a standalone executable

```bash
pip install nuitka
python -m nuitka --standalone --onefile --remove-output ring_election.py
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Jérémie
Decouchant. You are free to use, modify and share this code, including in
courses and student projects, as long as the copyright notice is kept.
