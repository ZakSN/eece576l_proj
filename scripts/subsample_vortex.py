#!/usr/bin/env python3
"""
subsample_vortex.py — split graph files into non-vortex (Group A) and vortex (Group B),
then select a random 10% subsample of "probably useful" vortex files.

Usage:
    python scripts/subsample_vortex.py ../graphs/*.npz
    python scripts/subsample_vortex.py '../graphs/*.npz'   # quoted glob: preserved for A
    python scripts/subsample_vortex.py --seed 42 ../graphs/*.npz

Output (stdout, space-separated for shell substitution):
    <Group A paths/globs>  <Group B subsampled paths/globs>

Diagnostics are written to stderr.
"""

import sys
import os
import glob as glob_module
import random
import re
import numpy as np
import argparse
from collections import defaultdict
from pathlib import Path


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
# Glob reduction
# ---------------------------------------------------------------------------

def _family_prefix(stem, granularity="family"):
    """
    Extract a glob prefix from a filename stem like 'zipcpu_10_03'.

    granularity='family'  → 'zipcpu_'       (groups all runs of a design)
    granularity='run'     → 'zipcpu_10_'    (groups all variants of one run)
    """
    if granularity == "run":
        # match "{word}_{number}_" at the start
        m = re.match(r'^([a-zA-Z][a-zA-Z0-9]*_\d+_)', stem)
        if m:
            return m.group(1)
    # fallback: just the family word(s) before the first digit block
    m = re.match(r'^([a-zA-Z][a-zA-Z0-9]*?)_\d', stem)
    if m:
        return m.group(1) + "_"
    return stem + "_"


def glob_reduce(filepaths, granularity="family"):
    """
    Reduce a list of filepaths to the most compact set of glob patterns that
    covers exactly those files.  A glob is used only when it matches *all*
    existing files in its group (i.e. no extra files would be pulled in).

    Returns a list of strings (globs or individual absolute/relative paths).
    """
    if not filepaths:
        return []

    groups = defaultdict(list)
    for fp in filepaths:
        p = Path(fp)
        prefix = _family_prefix(p.stem, granularity)
        groups[(str(p.parent), prefix, p.suffix)].append(fp)

    patterns = []
    for (directory, prefix, suffix), selected in groups.items():
        candidate = os.path.join(directory, f"{prefix}*{suffix}")
        all_matching = set(os.path.abspath(f) for f in glob_module.glob(candidate))
        if all_matching and all_matching == set(os.path.abspath(f) for f in selected):
            # Glob covers exactly the selected files — use it, preserving original path style
            # (relative if the input was relative, absolute otherwise)
            if any(not os.path.isabs(f) for f in selected):
                patterns.append(os.path.join(directory, f"{prefix}*{suffix}"))
            else:
                patterns.append(candidate)
        else:
            patterns.extend(selected)

    return patterns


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
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    # ------------------------------------------------------------------
    # Expand any literal globs (user passed quoted patterns like '../graphs/*.npz')
    # Track which original glob patterns cover only Group A files so we can
    # reconstruct compact patterns for them.
    # ------------------------------------------------------------------
    all_files = []
    original_a_globs = []   # original glob strings that expand to only non-vortex files

    has_literal_glob = any("*" in a or "?" in a for a in args.files)

    for arg in args.files:
        if "*" in arg or "?" in arg:
            expanded = sorted(glob_module.glob(arg))
            if not expanded:
                print(f"Warning: glob '{arg}' matched no files", file=sys.stderr)
                continue
            # If this glob only produces non-vortex files, save the pattern
            if not any("vortex" in os.path.basename(f) for f in expanded):
                original_a_globs.append(arg)
            all_files.extend(expanded)
        else:
            all_files.append(arg)

    all_files = list(dict.fromkeys(all_files))  # deduplicate, preserve order

    # ------------------------------------------------------------------
    # Split into Group A (no "vortex") and Group B ("vortex")
    # ------------------------------------------------------------------
    group_a = [f for f in all_files if "vortex" not in os.path.basename(f)]
    group_b = [f for f in all_files if "vortex"     in os.path.basename(f)]

    print(f"Group A (non-vortex): {len(group_a)} files", file=sys.stderr)
    print(f"Group B    (vortex) : {len(group_b)} files", file=sys.stderr)

    if not group_b:
        print("No vortex files found — outputting Group A only.", file=sys.stderr)
        output_parts = original_a_globs if (has_literal_glob and original_a_globs) \
                       else glob_reduce(group_a, granularity="family")
        print(" ".join(output_parts))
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
        output_parts = original_a_globs if (has_literal_glob and original_a_globs) \
                       else glob_reduce(group_a, granularity="family")
        print(" ".join(output_parts))
        return

    # ------------------------------------------------------------------
    # Subsample args.pct% of useful Group B files
    # ------------------------------------------------------------------
    n_subsample = max(1, round(len(useful_b) * args.pct / 100.0))
    subsample_b = sorted(random.sample(useful_b, n_subsample))
    print(f"Group B subsample ({args.pct:.4g}%): {n_subsample} / {len(useful_b)} useful files",
          file=sys.stderr)

    # ------------------------------------------------------------------
    # Build output
    # ------------------------------------------------------------------
    # Group A: use original glob if the user passed one that covers exactly the
    # non-vortex files; otherwise reconstruct per-family globs.
    if has_literal_glob and original_a_globs:
        a_parts = original_a_globs
    else:
        a_parts = glob_reduce(group_a, granularity="family")

    # Group B subsampled: group at run level (e.g. vortex_10_*.npz) since multiple
    # runs exist within the vortex family.
    b_parts = glob_reduce(subsample_b, granularity="run")

    output_parts = a_parts + b_parts
    print(" ".join(output_parts))


if __name__ == "__main__":
    main()
