#!/usr/bin/env python3
"""Fetch the KITTI odometry parts that the benchmarks use, without downloading
the 80 GB archive: ground-truth poses, and the first 80 scans of sequence 00
(about 160 MB). Members are read from KITTI's public zip files by HTTP range
requests. KITTI is published under CC BY-NC-SA 3.0.

Needs: pip install remotezip
Usage: fetch_kitti.py <output dir> [--poses-only]
"""
import sys

from remotezip import RemoteZip

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"


def main():
    out = sys.argv[1]
    with RemoteZip(BASE + "data_odometry_poses.zip") as archive:
        for seq in ("00", "02", "05", "06", "08"):
            archive.extract(f"dataset/poses/{seq}.txt", out)
    if "--poses-only" in sys.argv:
        return
    with RemoteZip(BASE + "data_odometry_velodyne.zip") as archive:
        for i in range(80):
            archive.extract(f"dataset/sequences/00/velodyne/{i:06d}.bin", out)


if __name__ == "__main__":
    main()
