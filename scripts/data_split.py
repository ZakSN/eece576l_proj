"""
data_split.py — single source of truth for the stratified train/val/test split.

Every script that splits T-graph data should import from here so the same
logic is always used.
"""

import os
import numpy as np


def family_of(graph_path):
    """Return the graph family from its file path.

    Family = first underscore-delimited token of the stem, e.g.:
        'regex_coprocessor_5_03.npz' -> 'regex'
        'zipcpu_42.npz'              -> 'zipcpu'
        'vortex_001.npz'             -> 'vortex'
    """
    stem = os.path.splitext(os.path.basename(graph_path))[0]
    return stem.split('_')[0]


def stratified_split(graphs, train_frac=0.8, val_frac=0.1, seed=0):
    """Split graphs into (train, val, test) stratified by graph family.

    One graph per family is reserved for each split to guarantee all three
    sets contain every family even for small families.  The remaining graphs
    of each family are distributed proportionally to the requested fractions.

    Args:
        graphs:     list of TGraph objects (must have a .graph path attribute)
        train_frac: fraction of graphs for training (default 0.8)
        val_frac:   fraction of graphs for validation (default 0.1)
        seed:       numpy RNG seed for reproducible shuffling

    Raises:
        ValueError if any family has fewer than 3 graphs.
    """
    rng = np.random.default_rng(seed)

    by_family = {}
    for g in graphs:
        by_family.setdefault(family_of(g.graph), []).append(g)

    train, val, test = [], [], []
    for fam in sorted(by_family.keys()):
        fam_graphs = by_family[fam]
        n = len(fam_graphs)
        if n < 3:
            raise ValueError(
                f"Family '{fam}' has only {n} graph(s); need >= 3 "
                "to place one in each split."
            )

        idx = rng.permutation(n)
        fam_graphs = [fam_graphs[i] for i in idx]

        train.append(fam_graphs[0])
        val.append(fam_graphs[1])
        test.append(fam_graphs[2])

        remaining = fam_graphs[3:]
        n_train = int(round(len(remaining) * train_frac))
        n_val   = int(round(len(remaining) * val_frac))
        train.extend(remaining[:n_train])
        val.extend(remaining[n_train:n_train + n_val])
        test.extend(remaining[n_train + n_val:])

    return train, val, test


def print_split_counts(split):
    """Print per-family graph counts for a split list."""
    counts = {}
    for g in split:
        fam = family_of(g.graph)
        counts.setdefault(fam, 0)
        counts[fam] += 1
    for fam in sorted(counts.keys()):
        print(f"  {fam:<12}: {counts[fam]:>4} graphs")
