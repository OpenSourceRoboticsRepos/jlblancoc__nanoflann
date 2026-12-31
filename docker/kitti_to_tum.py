#!/usr/bin/env python3
"""Convert KITTI odometry ground truth (3x4 matrices) to the TUM text format
(t x y z qx qy qz qw, with qw >= 0) that bench_loopclosure reads.

Usage: kitti_to_tum.py <kitti poses dir> <output dir> <seq> [<seq> ...]
"""
import os
import sys

import numpy as np


def quaternion(rot):
    """Unit quaternion (x, y, z, w), w >= 0, as the dominant eigenvector (Bar-Itzhack)."""
    k = np.array([
        [rot[0, 0] - rot[1, 1] - rot[2, 2], 0, 0, 0],
        [rot[1, 0] + rot[0, 1], rot[1, 1] - rot[0, 0] - rot[2, 2], 0, 0],
        [rot[2, 0] + rot[0, 2], rot[2, 1] + rot[1, 2], rot[2, 2] - rot[0, 0] - rot[1, 1], 0],
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1], np.trace(rot)],
    ]) / 3.0
    quat = np.linalg.eigh(k)[1][:, 3]
    return -quat if quat[3] < 0 else quat


def main():
    src, dst, seqs = sys.argv[1], sys.argv[2], sys.argv[3:]
    for seq in seqs:
        mats = np.loadtxt(os.path.join(src, seq + ".txt")).reshape(-1, 3, 4)
        with open(os.path.join(dst, seq + "-tum.txt"), "w", encoding="ascii") as out:
            for i, mat in enumerate(mats):
                row = [float(i), *mat[:, 3], *quaternion(mat[:, :3])]
                out.write(" ".join(f"{v:.12g}" for v in row) + "\n")
        print(f"{seq}: {len(mats)} poses", file=sys.stderr)


if __name__ == "__main__":
    main()
