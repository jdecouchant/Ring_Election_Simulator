#!/usr/bin/env python3
"""
Benchmark ring leader election algorithms.

Runs multiple random-seed repetitions of each algorithm for each ring size,
records total message counts, network consumption (bits on the wire,
see WireTracker for the message-size model) and latency, and produces:
  - <output>/results.csv              (per-run and summary statistics)
  - <output>/messages_total.png       (absolute counts, mean ± std band)
  - <output>/messages_per_node.png    (counts / n, mean ± std band)
  - <output>/bits_total.png           (network consumption in bits)
  - <output>/bits_per_node.png        (bits / n)
  - <output>/bits_per_message.png     (average message size in bits)
  - <output>/latency.png              (longest causal message chain, see LatencyTracker)
  - <output>/latency_per_node.png     (latency / n)

Usage examples:
  python benchmark.py
  python benchmark.py --sizes 5 10 20 50 100 --reps 30
  python benchmark.py --algorithms lcr hs franklin peterson --reps 50
  python benchmark.py --output my_results --seed 0
"""

import os
import sys

# ── Headless pygame — must be set before any project import ─────────────────
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

# Add project root to sys.path so project modules are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame
pygame.init()

import argparse
import csv
import statistics
import textwrap
import time
import zlib
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    sys.exit("matplotlib and numpy are required.  Install with: pip install matplotlib numpy")

from algorithms import MODULES
from constants import TRAVEL_SPEED, UNIDIRECTIONAL_ALGOS, BIDIRECTIONAL_ALGOS
from simulation import Simulation

# ── Defaults ─────────────────────────────────────────────────────────────────
DEFAULT_SIZES   = [5, 10, 20, 40, 80, 120, 200, 400, 700, 1000]
DEFAULT_REPS    = 20
# Choose dt so the fastest async link (2.0 * TRAVEL_SPEED) advances 0.25 edges
# per tick (slowest 0.4 * TRAVEL_SPEED advances 0.05 edges/tick), preserving
# asynchronous relative delays while running fast headlessly.
ASYNC_DT        = 0.25 / (2.0 * TRAVEL_SPEED)
SYNC_SPEED      = 1e6    # fast-forward lockstep when --sync is requested
SYNC_DT         = 0.05
MAX_STEPS       = 5_000_000  # safety limit per run

ALL_ALGORITHMS  = list(MODULES.keys())

ALGO_LABELS = {
    "lcr":                      "Chang-Roberts (LCR)",
    "le_lann":                  "Le Lann",
    "hs":                       "Hirschberg-Sinclair (HS)",
    "franklin":                 "Franklin",
    "franklin2":                "Chang-Roberts bidir (CR-bidir)",
    "dkr":                      "Dolev-Klawe-Rodeh (DKR)",
    "itai_rodeh":               "Itai-Rodeh (prob.)",
    "peterson":                 "Peterson",
    "alternate":                "Alternate",
    "hp":                       "Higham-Przytycka (HP)",
    "rks":                      "Rotem-Korach-Santoro (RKS)",
    "krs":                      "Korach-Rotem-Santoro (KRS)",
    "vlt":                      "van Leeuwen-Tan (VLT)",
    "bodlaender_van_leeuwen_p": "Bodlaender-van Leeuwen P",
    "bodlaender_van_leeuwen_d": "Bodlaender-van Leeuwen D",
}

# Message complexity shown in plot legends: (worst case, average case or None).
# Literature upper bounds; averages over random ID permutations:
#   LCR: Chang-Roberts 1979; Peterson: "about N log N" (Peterson 1982);
#   RKS / BVL-P / BVL-D: Bodlaender-van Leeuwen 1985 (Thm 2.1, 3.3, 3.6);
#   Alternate / HP: 1.44 N log₂N + O(N) (Fibonacci worst case).
COMPLEXITY = {
    "lcr":                      ("N(N+1)/2",              "N·H_N ≈ 0.69 N log₂N"),
    "le_lann":                  ("N²",                    "N²"),
    "hs":                       ("≤ 3N log₂N + 2N",       None),
    "franklin":                 ("2N(log₂N + 1)",         None),
    "franklin2":                ("≤ (N²+5N−2)/2",         None),
    "dkr":                      ("≤ 1.5 N log₂N + O(N)",  None),
    "itai_rodeh":               ("unbounded (prob.)",     "O(N log N) expected"),
    "peterson":                 ("≤ 2N log₂N + N",        "≈ N log₂N"),
    "alternate":                ("≤ 1.44 N log₂N + O(N)", None),
    "hp":                       ("≤ 1.44 N log₂N + O(N)", None),
    "rks":                      ("N(N+1)/2",              "0.707 N·H_N ≈ 0.49 N log₂N"),
    "krs":                      ("≤ 1.89 N log₂N + O(N)", None),
    "vlt":                      ("≤ 1.44 N log₂N + O(N)", None),
    "bodlaender_van_leeuwen_p": ("N(N+1)/2",              "0.707 N·H_N ≈ 0.49 N log₂N"),
    "bodlaender_van_leeuwen_d": ("(N²+10N)/4",            "≤ 0.71 N·H_N ≈ 0.49 N log₂N"),
}

# Worst-case message counts from COMPLEXITY as functions of N (O(N) terms
# dropped), used to order plot legends by decreasing worst case.
WORST_CASE = {
    "lcr":                      lambda N: N * (N + 1) / 2,
    "le_lann":                  lambda N: N ** 2,
    "hs":                       lambda N: 3 * N * np.log2(N) + 2 * N,
    "franklin":                 lambda N: 2 * N * (np.log2(N) + 1),
    "franklin2":                lambda N: (N ** 2 + 5 * N - 2) / 2,
    "dkr":                      lambda N: 1.5 * N * np.log2(N),
    "itai_rodeh":               lambda N: float("inf"),
    "peterson":                 lambda N: 2 * N * np.log2(N) + N,
    "alternate":                lambda N: 1.44 * N * np.log2(N),
    "hp":                       lambda N: 1.44 * N * np.log2(N),
    "rks":                      lambda N: N * (N + 1) / 2,
    "krs":                      lambda N: 1.89 * N * np.log2(N),
    "vlt":                      lambda N: 1.44 * N * np.log2(N),
    "bodlaender_van_leeuwen_p": lambda N: N * (N + 1) / 2,
    "bodlaender_van_leeuwen_d": lambda N: (N ** 2 + 10 * N) / 4,
}

UNIDIRECTIONAL = UNIDIRECTIONAL_ALGOS
BIDIRECTIONAL  = BIDIRECTIONAL_ALGOS


# ── Core runner ───────────────────────────────────────────────────────────────

class WireTracker:
    """
    Records every message delivery to estimate network consumption in bits.

    Wire model: every message of a run has the same fixed-width header, sized
    to fit the largest value each field takes during that run:
      - ID field     : max(⌈log2(n+1)⌉, bits of largest carried value)
      - type tag     : ⌈log2(#distinct message types used)⌉   (0 if only one)
      - phase/round  : bits of the largest phase       (0 if never used)
      - hop counter  : bits of the largest hop count   (0 if never used)
      - VLT q flag, Itai-Rodeh duplicate bit: bits of their largest value
    Direction is not encoded: the receiver knows the port a message came in on.
    """

    def __init__(self, n: int):
        self.n         = n
        self.count     = 0
        self.types     = set()
        self.max_value = 0
        self.max_phase = 0
        self.max_hops  = 0
        self.hops_used = False
        self.max_q     = 0
        self.max_dup   = 0

    def record(self, msg) -> None:
        self.count += 1
        self.types.add(msg.msg_type)
        if isinstance(msg.value, int):
            self.max_value = max(self.max_value, msg.value)
        self.max_phase = max(self.max_phase, msg.phase)
        if msg.hops_remaining != 1:     # 1 is the Message default
            self.hops_used = True
        self.max_hops  = max(self.max_hops, msg.hops_remaining)
        self.max_q     = max(self.max_q, int(getattr(msg, "q", 0)))
        self.max_dup   = max(self.max_dup, int(getattr(msg, "duplicate", False)))

    def bits_per_message(self) -> int:
        id_bits    = max(self.n.bit_length(), self.max_value.bit_length())
        type_bits  = (len(self.types) - 1).bit_length() if self.types else 0
        phase_bits = self.max_phase.bit_length()
        hops_bits  = self.max_hops.bit_length() if self.hops_used else 0
        extra_bits = self.max_q.bit_length() + self.max_dup.bit_length()
        return id_bits + type_bits + phase_bits + hops_bits + extra_bits

    def total_bits(self) -> int:
        return self.count * self.bits_per_message()


class LatencyTracker:
    """
    Measures latency as the length of the longest causal chain of messages
    (Lamport clocks that tick only on sends): a message sent at start has
    depth 1, and a message sent by a node gets depth = 1 + the largest depth
    that node has received so far.  The latency of a run is the largest
    depth delivered, i.e. its duration in time units when every message
    takes one time unit and local computation is instantaneous.
    """

    def __init__(self, sim):
        self.sim     = sim
        self.clock   = [0] * sim.n
        self.latency = 0
        for msg in sim.messages:        # sent at start by init_messages
            msg.depth = 1

    def deliver(self, msg) -> None:
        depth = self._depth(msg)
        node  = msg.dst.idx
        self.clock[node] = max(self.clock[node], depth)
        self.latency     = max(self.latency, depth)

    def stamp_new(self, start: int) -> None:
        """Stamp messages appended to sim.messages since index start."""
        for msg in self.sim.messages[start:]:
            self._depth(msg)

    def restamp(self, msg) -> None:
        """A message re-routed in place (e.g. HS inform relay) is a new send."""
        msg.depth = self.clock[msg.src.idx] + 1

    def _depth(self, msg) -> int:
        if not hasattr(msg, "depth"):
            msg.depth = self.clock[msg.src.idx] + 1
        return msg.depth


def run_one(algorithm: str, n: int, seed: int, sync: bool = False,
) -> tuple[int | None, int | None, int | None, list[int]]:
    """
    Run one simulation to completion.
    Returns (message_count, bits, latency, uids); counts are None on timeout.
    """
    # Itai-Rodeh draws IDs from [0, n] for O(n log n) expected messages
    # (the default ir_id_range=1 uses binary IDs and degrades to O(n²)).
    sim = Simulation(n=n, seed=seed, algorithm=algorithm, scenario="random",
                     ir_id_range=n, sync=sync)
    if sync:
        sim.speed = SYNC_SPEED
        step_dt   = SYNC_DT
    else:
        sim.speed = 1.0
        step_dt   = ASYNC_DT
    uids = [node.uid for node in sim.nodes]

    # Every link traversal ends in exactly one _on_arrive call; messages are
    # sent from _on_arrive or _execute_deferred.
    wire       = WireTracker(n)
    latency    = LatencyTracker(sim)
    on_arrive  = sim._on_arrive
    execute    = sim._execute_deferred
    def tracked_arrive(msg):
        wire.record(msg)
        latency.deliver(msg)
        start = len(sim.messages)
        on_arrive(msg)
        latency.stamp_new(start)
    def tracked_execute(msg):
        start = len(sim.messages)
        execute(msg)
        latency.stamp_new(start)
        if msg.state == "traveling":
            latency.restamp(msg)
    sim._on_arrive        = tracked_arrive
    sim._execute_deferred = tracked_execute

    sim.start()

    for _ in range(MAX_STEPS):
        sim.update(step_dt)
        if sim.phase == "done" and not sim.messages:
            return sim.stats["created"], wire.total_bits(), latency.latency, uids

    return None, None, None, uids  # timed out


# ── Benchmark driver ──────────────────────────────────────────────────────────

RUNS_FIELDS = ["algorithm", "n", "rep", "seed", "messages", "bits", "latency", "uids"]


def load_runs(path: Path, algorithms: list[str], sizes: list[int],
) -> dict[str, dict[int, list[tuple[int, int, int]]]]:
    """Load existing per-run (messages, bits, latency) triples from a runs CSV."""
    results = {algo: {n: [] for n in sizes} for algo in algorithms}
    if not path.exists():
        return results
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            algo = row["algorithm"]
            n    = int(row["n"])
            msgs = row.get("messages", "")
            bits = row.get("bits", "")
            lat  = row.get("latency", "")
            if algo in results and n in results[algo] and msgs and bits and lat:
                results[algo][n].append((int(msgs), int(bits), int(lat)))
    return results


def migrate_runs(path: Path) -> None:
    """Older runs.csv files lack the bits or latency column: move them aside so
    runs are redone."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        header = next(csv.reader(f), [])
    missing = [c for c in ("bits", "latency") if c not in header]
    if not missing:
        return
    old = path.with_suffix(f".csv.no_{missing[-1]}")
    path.rename(old)
    print(f"  {path} has no '{missing[-1]}' column — moved to {old}, "
          "all runs will be redone")


def drop_runs(path: Path, algorithms: set[str]) -> None:
    """Remove all cached runs for the given algorithms from runs.csv."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        reader    = csv.DictReader(f)
        fieldnames = reader.fieldnames
        keep      = [row for row in reader if row["algorithm"] not in algorithms]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(keep)
    dropped = set(algorithms)
    print(f"  Dropped cached runs for: {', '.join(sorted(dropped))}")


def benchmark(
    algorithms: list[str],
    sizes: list[int],
    reps: int,
    base_seed: int,
    runs_path: Path,
    sync: bool = False,
) -> dict[str, dict[int, list[tuple[int, int, int]]]]:
    """
    Returns results[algo][n] = list of (messages, bits, latency), one per completed rep.
    Loads existing results from runs_path and only runs missing reps.
    """
    results  = load_runs(runs_path, algorithms, sizes)
    is_new   = not runs_path.exists()
    needed   = sum(max(0, reps - len(results[a][n]))
                   for a in algorithms for n in sizes)

    if needed == 0:
        print("\n  All results already cached — no runs needed.")
        return results

    done = 0
    t0   = time.monotonic()

    with open(runs_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(RUNS_FIELDS)

        for algo in algorithms:
            algo_needed = sum(max(0, reps - len(results[algo][n])) for n in sizes)
            if algo_needed:
                print(f"\n  {ALGO_LABELS.get(algo, algo)}")
            for n in sizes:
                existing = len(results[algo][n])
                to_run   = max(0, reps - existing)
                if to_run == 0:
                    continue
                timeouts = 0
                for rep in range(existing, existing + to_run):
                    seed = (base_seed + rep * 997 + n * 7 + zlib.crc32(algo.encode())) & 0xFFFF_FFFF  # str hash() varies per process
                    count, bits, lat, uids = run_one(algo, n, seed, sync=sync)
                    uid_str = " ".join(map(str, uids))
                    if count is not None:
                        results[algo][n].append((count, bits, lat))
                        writer.writerow([algo, n, rep, seed, count, bits, lat, uid_str])
                    else:
                        timeouts += 1
                        writer.writerow([algo, n, rep, seed, "", "", "", uid_str])
                    f.flush()
                    done += 1

                counts = [m for m, _, _ in results[algo][n]]
                bits   = [b for _, b, _ in results[algo][n]]
                lats   = [t for _, _, t in results[algo][n]]
                mean   = statistics.mean(counts) if counts else float("nan")
                std    = statistics.stdev(counts) if len(counts) > 1 else 0.0
                bmean  = statistics.mean(bits) if bits else float("nan")
                tmean  = statistics.mean(lats) if lats else float("nan")
                to_str = f"  ({timeouts} timeout{'s' if timeouts != 1 else ''})" if timeouts else ""
                print(f"    n={n:>4}  mean={mean:>8.1f}  std={std:>7.1f}"
                      f"  bits={bmean:>10.0f}  latency={tmean:>7.1f}{to_str}")

    elapsed = time.monotonic() - t0
    avg     = elapsed / done * 1000 if done else 0
    print(f"\n  Finished {done} new runs in {elapsed:.1f}s ({avg:.1f} ms/run average)")
    return results


# ── Output: CSV ───────────────────────────────────────────────────────────────

def save_csv(results: dict, sizes: list[int], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "n", "reps", "mean", "std", "min", "max",
                         "bits_mean", "bits_std", "bits_min", "bits_max",
                         "latency_mean", "latency_std", "latency_min", "latency_max"])
        for algo, size_data in results.items():
            for n in sizes:
                if not size_data[n]:
                    continue
                counts = [m for m, _, _ in size_data[n]]
                bits   = [b for _, b, _ in size_data[n]]
                lats   = [t for _, _, t in size_data[n]]
                mean   = statistics.mean(counts)
                std    = statistics.stdev(counts) if len(counts) > 1 else 0.0
                bmean  = statistics.mean(bits)
                bstd   = statistics.stdev(bits) if len(bits) > 1 else 0.0
                tmean  = statistics.mean(lats)
                tstd   = statistics.stdev(lats) if len(lats) > 1 else 0.0
                writer.writerow([
                    algo, n, len(counts),
                    f"{mean:.2f}", f"{std:.2f}",
                    min(counts), max(counts),
                    f"{bmean:.2f}", f"{bstd:.2f}",
                    min(bits), max(bits),
                    f"{tmean:.2f}", f"{tstd:.2f}",
                    min(lats), max(lats),
                ])


# ── Output: plots ─────────────────────────────────────────────────────────────

# metric key -> (y label, legend/title description, value of one run)
METRICS = {
    "messages_total":    ("Total messages", "Total messages",
                          lambda msgs, bits, lat, n: msgs),
    "messages_per_node": ("Messages / n", "Messages per node (total messages / n)",
                          lambda msgs, bits, lat, n: msgs / n),
    "bits_total":        ("Total bits sent", "Network consumption (total bits sent)",
                          lambda msgs, bits, lat, n: bits),
    "bits_per_node":     ("Bits / n", "Network consumption per node (total bits / n)",
                          lambda msgs, bits, lat, n: bits / n),
    "bits_per_message":  ("Bits / message", "Average message size (bits / message)",
                          lambda msgs, bits, lat, n: bits / msgs),
    "latency":           ("Latency (time units)",
                          "Latency (longest causal chain of messages, 1 time unit per message)",
                          lambda msgs, bits, lat, n: lat),
    "latency_per_node":  ("Latency / n", "Latency per node (latency / n)",
                          lambda msgs, bits, lat, n: lat / n),
}


def _make_plot(
    results: dict,
    sizes: list[int],
    path: Path,
    metric: str = "messages_total",
    selection: str = "",
) -> None:
    ylabel, metric_txt, value = METRICS[metric]
    # Decreasing worst case at the largest ring size; unknown algorithms last.
    n_max  = max(sizes)
    algos  = sorted(results.keys(),
                    key=lambda a: -WORST_CASE.get(a, lambda N: -1)(n_max))
    cmap   = plt.get_cmap("tab20")
    colors = [cmap(i / max(len(algos) - 1, 1)) for i in range(len(algos))]

    fig, ax = plt.subplots(figsize=(16, 9))

    for algo, color in zip(algos, colors):
        xs, means, stds = [], [], []
        for n in sizes:
            vals = [value(m, b, t, n) for m, b, t in results[algo][n]]
            if not vals:
                continue
            xs.append(n)
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)

        if not xs:
            continue

        xs    = np.array(xs, dtype=float)
        means = np.array(means)
        stds  = np.array(stds)
        label = f"{ALGO_LABELS.get(algo, algo)}  [{_direction(algo)}]"
        if algo in COMPLEXITY:
            worst, avg = COMPLEXITY[algo]
            label += f"\n    worst: {worst}" + (f"   avg: {avg}" if avg else "")

        ax.plot(xs, means, marker="o", markersize=4, linewidth=1.6,
                label=label, color=color)
        ax.fill_between(xs, means - stds, means + stds,
                        alpha=0.12, color=color)

    reps = max(len(results[a][n]) for a in algos for n in sizes)

    ax.set_xlabel("Ring size  n", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(
        f"Leader election — {metric_txt.lower()} vs ring size\n{selection}",
        fontsize=13,
    )
    legend = ax.legend(
        fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0),
        framealpha=0.9, edgecolor="#ccc",
        title=(f"{textwrap.fill(selection, 45)}\n"
               f"y: {metric_txt}\n"
               "line = mean, band = ± 1 std\n"
               f"over up to {reps} random ID assignments per n\n"
               "[uni] = unidirectional ring, [bi] = bidirectional ring\n"
               "worst / avg = message complexity (avg: random IDs)\n"
               f"sorted by decreasing worst case at n = {max(sizes)}"),
        title_fontsize=8,
    )
    legend._legend_box.align = "left"
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def _direction(algo: str) -> str:
    if algo in UNIDIRECTIONAL:
        return "uni"
    if algo in BIDIRECTIONAL:
        return "bi"
    return "?"


def save_plots(results: dict, sizes: list[int], output_dir: Path) -> None:
    # Le Lann is n² and squashes every other curve.
    EXCLUDE      = {"le_lann"}
    excluded_txt = "excluding Le Lann (n² messages)"

    uni     = {k: v for k, v in results.items() if k in UNIDIRECTIONAL}
    bidir   = {k: v for k, v in results.items() if k in BIDIRECTIONAL}
    det     = {k: v for k, v in results.items() if k not in EXCLUDE}
    uni_det = {k: v for k, v in uni.items() if k not in EXCLUDE}

    variants = [
        ("",                  results, "All algorithms (unidirectional + bidirectional)"),
        ("_det",              det,     f"All algorithms (uni + bidirectional), {excluded_txt}"),
        ("_unidirectional",   uni,     "Unidirectional-ring algorithms only"),
        ("_unidirectional_det", uni_det, f"Unidirectional-ring algorithms only, {excluded_txt}"),
        ("_bidirectional",    bidir,   "Bidirectional-ring algorithms only"),
    ]
    for suffix, subset, selection in variants:
        if not subset:
            continue
        for metric in METRICS:
            _make_plot(subset, sizes, output_dir / f"{metric}{suffix}.png",
                       metric=metric, selection=selection)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--algorithms", "-a", nargs="+", default=ALL_ALGORITHMS,
        choices=ALL_ALGORITHMS, metavar="ALGO",
        help=f"Algorithms to include (default: all {len(ALL_ALGORITHMS)}).\n"
             f"Choices: {ALL_ALGORITHMS}",
    )
    parser.add_argument(
        "--sizes", "-n", nargs="+", type=int, default=DEFAULT_SIZES,
        metavar="N",
        help=f"Ring sizes to test (default: {DEFAULT_SIZES})",
    )
    parser.add_argument(
        "--reps", "-r", type=int, default=DEFAULT_REPS,
        help=f"Repetitions per (algorithm, size) pair (default: {DEFAULT_REPS})",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("benchmark_results"),
        metavar="DIR",
        help="Output directory for CSV and PNG plots (default: benchmark_results/)",
    )
    parser.add_argument(
        "--rerun", nargs="+", default=[],
        choices=ALL_ALGORITHMS, metavar="ALGO",
        help="Discard cached results for these algorithms and re-run them from scratch.",
    )
    parser.add_argument(
        "--sync", action="store_true",
        help="Use uniform synchronous link delays (default: asynchronous random link speeds).",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Benchmarking {len(args.algorithms)} algorithm(s) × "
          f"{len(args.sizes)} ring size(s) × {args.reps} rep(s) target "
          f"({'sync' if args.sync else 'async'})")
    print(f"Ring sizes : {args.sizes}")
    print(f"Algorithms : {args.algorithms}")

    runs_path = args.output / "runs.csv"
    migrate_runs(runs_path)
    if args.rerun:
        drop_runs(runs_path, set(args.rerun))
    results   = benchmark(args.algorithms, args.sizes, args.reps, args.seed,
                          runs_path, sync=args.sync)

    csv_path = args.output / "results.csv"
    save_csv(results, args.sizes, csv_path)
    print("\nResults:")
    print(f"  Saved: {csv_path}")
    print(f"  Saved: {runs_path}")

    save_plots(results, args.sizes, args.output)


if __name__ == "__main__":
    main()
