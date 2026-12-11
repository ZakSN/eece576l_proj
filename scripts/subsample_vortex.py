#!/usr/bin/env python3
"""
subsample_vortex.py — split graph files into non-vortex (Group A) and vortex (Group B),
then select a random subsample of "probably useful" vortex files.

Usage:
    python scripts/subsample_vortex.py ../graphs/*.npz
    python scripts/subsample_vortex.py --seed 42 --pct 20 ../graphs/*.npz
    python scripts/subsample_vortex.py --seed 42 --count 10 ../graphs/*.npz

Output (stdout, one path per line for use with $() or mapfile):
    <all Group A paths>
    <subsampled Group B paths>

Diagnostics are written to stderr.
"""

import sys
import os
import glob as glob_module
import random
import numpy as np
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_split import family_of


# ---------------------------------------------------------------------------
# Usefulness check
# ---------------------------------------------------------------------------

def is_probably_useful(filepath):
    """Return True if the .npz file has at least 2 u_edges (non-trivial routing target)."""
    try:
        with np.load(filepath, allow_pickle=False) as f:
            if "u_edges" not in f:
                return False
            u_edges = f["u_edges"].reshape(-1, 2)
            return u_edges.shape[0] > 1
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+",
                        help="Graph file paths or quoted glob patterns, e.g. '../graphs/*.npz'")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for reproducible subsampling")
    parser.add_argument("--pct", type=float, default=10.0,
                        help="Percentage of useful vortex files to sample (default: 10)")
    parser.add_argument("--count", "-n", type=int, default=None,
                        help="Exact number of vortex files to sample (overrides --pct)")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    # ------------------------------------------------------------------
    # Expand any literal globs (user passed quoted patterns like '../graphs/*.npz')
    # ------------------------------------------------------------------
    all_files = []
    for arg in args.files:
        if "*" in arg or "?" in arg:
            expanded = sorted(glob_module.glob(arg))
            if not expanded:
                print(f"Warning: glob '{arg}' matched no files", file=sys.stderr)
                continue
            all_files.extend(expanded)
        else:
            all_files.append(arg)

    all_files = list(dict.fromkeys(all_files))  # deduplicate, preserve order

    # ------------------------------------------------------------------
    # Split into Group A (no "vortex") and Group B ("vortex")
    # ------------------------------------------------------------------
    group_a = [f for f in all_files if family_of(f) != 'vortex']
    group_b = [f for f in all_files if family_of(f) == 'vortex']

    print(f"Group A (non-vortex): {len(group_a)} files", file=sys.stderr)
    print(f"Group B    (vortex) : {len(group_b)} files", file=sys.stderr)

    if not group_b:
        print("No vortex files found — outputting Group A only.", file=sys.stderr)
        print("\n".join(group_a))
        return

    # ------------------------------------------------------------------
    # Filter Group B to probably-useful files
    # ------------------------------------------------------------------
    print("Checking vortex files for useful content...", file=sys.stderr)
    useful_b = []
    empty_b  = []
    for fp in group_b:
        (useful_b if is_probably_useful(fp) else empty_b).append(fp)

    print(f"  Useful : {len(useful_b)}/{len(group_b)}", file=sys.stderr)
    if empty_b:
        print(f"  Skipped (empty u_edges): {len(empty_b)}", file=sys.stderr)

    if not useful_b:
        print("No useful vortex files — outputting Group A only.", file=sys.stderr)
        print("\n".join(group_a))
        return

    # ------------------------------------------------------------------
    # Subsample Group B
    # ------------------------------------------------------------------
    if args.count is not None:
        n_subsample = min(args.count, len(useful_b))
        label = f"--count {args.count}"
    else:
        n_subsample = max(1, round(len(useful_b) * args.pct / 100.0))
        label = f"{args.pct:.4g}%"

    subsample_b = sorted(random.sample(useful_b, n_subsample))
    print(f"Group B subsample ({label}): {n_subsample} / {len(useful_b)} useful files",
          file=sys.stderr)

    # ------------------------------------------------------------------
    # Output: one path per line
    # ------------------------------------------------------------------
    output = group_a + subsample_b
    print("\n".join(output))


if __name__ == "__main__":
    main()
