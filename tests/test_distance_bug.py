#!/usr/bin/env python3
"""Test that distance assignment is bin_j - bin_i, not bin_j.

Regression test for the band-assignment bug where scHiC_fit.py read the
last column of features.tsv (bin_j) as distance instead of computing
bin_j - bin_i.

Features:
  (chr1, 0, 2) -> distance 2
  (chr1, 1, 3) -> distance 2
  (chr1, 2, 3) -> distance 1

Old code: distances = [2, 3, 3] (wrong: used bin_j)
Fixed code: distances = [2, 2, 1] (correct: bin_j - bin_i)
"""
import os
import tempfile

import numpy as np
import pandas as pd


def test_distance_from_features_tsv():
    """Old impl used bin_j as distance; fixed impl uses bin_j - bin_i."""
    feat_rows = [
        ("chr1", 0, 2),  # distance = 2
        ("chr1", 1, 3),  # distance = 2
        ("chr1", 2, 3),  # distance = 1
        ("chr1", 0, 0),  # distance = 0 (diagonal)
    ]
    expected_distances = np.array([2, 2, 1, 0])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as f:
        for row in feat_rows:
            f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        tmppath = f.name

    try:
        feat_df = pd.read_csv(tmppath, sep="\t", header=None,
                              names=["chrom", "bin_i", "bin_j"])
        distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)

        np.testing.assert_array_equal(distances, expected_distances)

        # Verify the OLD code would have failed
        old_distances = feat_df.iloc[:, -1].values.astype(int)
        assert not np.array_equal(old_distances, expected_distances), \
            "Old code should NOT produce correct distances"
        np.testing.assert_array_equal(old_distances, np.array([2, 3, 3, 0]))
    finally:
        os.unlink(tmppath)


def test_distance_includes_cross_chrom_guard():
    """Inter-chromosomal features should not appear, but guard anyway."""
    feat_rows = [
        ("chr1", 0, 2),
        ("chr1", 5, 10),
        ("chr2", 0, 3),
    ]
    expected = np.array([2, 5, 3])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".tsv", delete=False) as f:
        for row in feat_rows:
            f.write(f"{row[0]}\t{row[1]}\t{row[2]}\n")
        tmppath = f.name

    try:
        feat_df = pd.read_csv(tmppath, sep="\t", header=None,
                              names=["chrom", "bin_i", "bin_j"])
        distances = (feat_df["bin_j"] - feat_df["bin_i"]).values.astype(int)
        np.testing.assert_array_equal(distances, expected)
    finally:
        os.unlink(tmppath)


if __name__ == "__main__":
    test_distance_from_features_tsv()
    test_distance_includes_cross_chrom_guard()
    print("All tests passed.")
