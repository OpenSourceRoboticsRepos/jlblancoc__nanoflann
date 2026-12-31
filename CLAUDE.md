# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What it is

nanoflann is a header-only C++ KD-tree library (`include/nanoflann.hpp`). The Euclidean core is
C++11; the part described in the RA-L 2026 paper (doi 10.1109/LRA.2026.3747624, arXiv 2610.15215)
needs C++17:

- product manifolds declared at compile time: `Rn<N>`, `SO2`, `SO3`, `Sn<N>`/`S2`, `SE2`, `SE3`,
  `Torus<N>`, `Product<...>`, used through `Manifold_Adaptor<Space, T, Dataset>`;
- the incremental index `KDTreeSingleIndexIncrementalAdaptor` and its version with a background
  rebuild thread, `KDTreeSingleIndexIncrementalAdaptorMT`.

Conventions: distances are squared; quaternions are (x, y, z, w), unit norm; angles in [-pi, pi];
the SO(3) distance is chordal, `min(|p-q|^2, |p+q|^2)`.

## Build and test

```bash
sudo apt-get install build-essential cmake libgtest-dev libeigen3-dev
cmake -S . -B build && cmake --build build -j2 && ctest --test-dir build
```

## Architecture

- `KDTreeBaseClass`: build, `searchLevel` (Euclidean) and `searchLevelManifold` (carries the node
  region, Algorithm 1 of the paper).
- `Manifold_Adaptor`: `evalMetric` (leaf distance), `pointToIntervalDist` (Eq. 2) and the
  quaternion block bound (Eq. 3), active when `hasQuaternionBlock` is true.
- `tests/`: GoogleTest suites; `examples/`: one file per use case.
- The paper's benchmarks are in another repository, https://github.com/MRPT/nanoflann-benchmark.

## Docker (replication of the paper)

`Dockerfile` builds the unit tests, the authors' benchmarks (pinned commit) and three checks:

- `docker/verify_exact.cpp`: exactness, Table II, seam, sign conventions, loose bound; own distances
- `docker/verify_incremental.cpp`: exactness of the incremental indices under churn
- `docker/verify_nigh.cpp`: exactness of the nigh baseline under its own metric
- `docker/fetch_kitti.py`, `docker/kitti_to_tum.py`, `docker/kitti_loader_bin.cpp`: KITTI input
- `docker/run_demo.sh` (parts selected with `PARTS`) and `docker/evaluate.py` (paper vs measured)

```bash
docker build -t nanoflann-demo .
docker run --rm nanoflann-demo                                             # no data needed
docker run --rm -v <data>/dataset:/data:ro -v <results>:/out nanoflann-demo  # with KITTI
```
