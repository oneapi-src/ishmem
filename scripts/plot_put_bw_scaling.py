#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: BSD-3-Clause

"""Plot the output of put_nbi_bw_scaling{,_qp}.

Reads the two tables the benchmarks print:

  msg_bytes   1    2    4  ...     <- bandwidth (GB/s), one column per #WG
  8           0.1  0.2  0.4 ...

  #WG  #threads  MOPS  BW(MB/s)    <- 8-byte put rate

and writes one PNG: bandwidth against message size (one line per #WG) and
the 8-byte put rate against #WG.  Lines that are not part of a table, such as
runtime warnings interleaved by mpirun, are ignored.

Usage: plot_put_bw_scaling.py RESULT_FILE PLOT_FILE [--max-groups N] [--title T]
"""

import argparse
import sys


def parse_number(tok):
    try:
        return float(tok)
    except ValueError:
        return None


def parse(path):
    """Return (groups, {msg_bytes: [GB/s per group]}, [(wg, mops)])."""
    groups = []
    bw = {}
    rate = []
    table = None
    with open(path) as f:
        for line in f:
            toks = line.split()
            if not toks:
                continue
            if toks[0] == "msg_bytes":
                groups = [int(t) for t in toks[1:]]
                table = "bw"
                continue
            if toks[0] == "#WG":
                table = "rate"
                continue
            nums = [parse_number(t) for t in toks]
            if None in nums:
                table = None if toks[0].startswith("===") else table
                continue
            if table == "bw" and len(nums) == len(groups) + 1:
                bw[int(nums[0])] = nums[1:]
            elif table == "rate" and len(nums) == 4:
                rate.append((int(nums[0]), nums[2]))
    return groups, bw, rate


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_file")
    ap.add_argument("plot_file")
    ap.add_argument("--max-groups", type=int, default=0, help="drop #WG columns above this")
    ap.add_argument("--title", default="NBI PUT bandwidth scaling")
    args = ap.parse_args()

    groups, bw, rate = parse(args.result_file)
    if not bw:
        print(f"{args.result_file}: no bandwidth table found", file=sys.stderr)
        return 1

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required for --plot (pip install matplotlib)", file=sys.stderr)
        return 1

    keep = [i for i, g in enumerate(groups) if args.max_groups <= 0 or g <= args.max_groups]
    sizes = sorted(bw)

    fig, (ax_bw, ax_rate) = plt.subplots(1, 2, figsize=(14, 5.5))
    for i in keep:
        ax_bw.plot(
            sizes, [bw[s][i] for s in sizes], marker="o", markersize=3, label=f"{groups[i]} WG"
        )
    ax_bw.set_xscale("log", base=2)
    ax_bw.set_xlabel("message size per WG (bytes)")
    ax_bw.set_ylabel("bandwidth (GB/s)")
    ax_bw.set_title("PUT bandwidth")
    ax_bw.grid(True, which="both", alpha=0.3)
    ax_bw.legend(fontsize="small", ncol=2)

    rate = [(g, m) for g, m in rate if args.max_groups <= 0 or g <= args.max_groups]
    if rate:
        ax_rate.plot([g for g, _ in rate], [m for _, m in rate], marker="o")
        ax_rate.set_xscale("log", base=2)
    ax_rate.set_xlabel("#WG")
    ax_rate.set_ylabel("MOPS")
    ax_rate.set_title("8-byte PUT rate")
    ax_rate.grid(True, which="both", alpha=0.3)

    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(args.plot_file, dpi=120)
    return 0


if __name__ == "__main__":
    sys.exit(main())
