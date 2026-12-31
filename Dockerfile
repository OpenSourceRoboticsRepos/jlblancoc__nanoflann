# Replication of the experiments of the nanoflann paper (IEEE RA-L 2026,
# doi 10.1109/LRA.2026.3747624, arXiv 2610.15215). CPU only.
#
#   docker build -t nanoflann-demo .
#
# Without data (about 20 min): unit tests, exactness against an independent
# exhaustive search (Table II), nigh/MPNN comparison (Table III), RRT* on SE(2).
#   docker run --rm nanoflann-demo
#
# With KITTI (170 MB; also Table IV, Fig. 4 and the Euclidean comparison; 1 h):
#   pip install remotezip && python3 docker/fetch_kitti.py <data>
#   docker run --rm -v <data>/dataset:/data:ro -v <results>:/out nanoflann-demo
# <results> must be writable by uid 1000. Select parts with, for example,
#   -e PARTS="loop incremental"
#
# The benchmarks are the authors' (MRPT/nanoflann-benchmark, pinned below) and
# build with -march=native: run the image on the machine type that built it.
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git python3 python3-numpy \
      libeigen3-dev libflann-dev liblz4-dev libpcl-dev libgtest-dev \
 && rm -rf /var/lib/apt/lists/*

ARG BENCH_COMMIT=dcb8191
RUN git clone https://github.com/MRPT/nanoflann-benchmark.git /opt/bench \
 && git -C /opt/bench checkout -q ${BENCH_COMMIT} \
 && /opt/bench/incrementalTests/fetch_ikdtree.sh

COPY CMakeLists.txt package.xml /opt/nanoflann/
COPY include /opt/nanoflann/include
COPY scripts /opt/nanoflann/scripts
COPY examples /opt/nanoflann/examples
COPY tests /opt/nanoflann/tests
ARG JOBS=2
ENV NF_INC=/opt/nanoflann/include

RUN cmake -S /opt/nanoflann -B /opt/build/tests -DCMAKE_BUILD_TYPE=Release \
      -DNANOFLANN_BUILD_EXAMPLES=OFF \
 && cmake --build /opt/build/tests -j${JOBS}

RUN for t in manifoldLibTests loopClosureTests rrtTests multiLibTests; do \
      cmake -S /opt/bench/$t -B /opt/build/$t -DCMAKE_BUILD_TYPE=Release \
        -DNANOFLANN_INCLUDE_DIR=${NF_INC} \
      && cmake --build /opt/build/$t -j${JOBS} || exit 1; \
    done

COPY docker /opt/nanoflann/docker

# Incremental benchmark: the KITTI scans are read directly, without MOLA/ROS.
RUN cp /opt/nanoflann/docker/kitti_loader_bin.cpp /opt/bench/incrementalTests/kitti_loader.cpp \
 && cmake -S /opt/bench/incrementalTests -B /opt/build/incrementalTests \
      -DNANOFLANN_INCLUDE_DIR=${NF_INC} -DCMAKE_CXX_FLAGS=-DHAVE_MOLA_KITTI \
 && cmake --build /opt/build/incrementalTests -j${JOBS}

RUN cd /opt/nanoflann/docker && F="-std=c++17 -O3 -DNDEBUG -march=native -I${NF_INC}" \
 && g++ $F verify_exact.cpp -o /opt/build/verify_exact \
 && g++ $F verify_incremental.cpp -o /opt/build/verify_incremental -pthread \
 && g++ $F -I/usr/include/eigen3 -I/opt/build/manifoldLibTests/_deps/nigh-src/src \
      verify_nigh.cpp -o /opt/build/verify_nigh

RUN mkdir -p /out /data && chown 1000:1000 /out
USER 1000
WORKDIR /out
ENV OUT=/out DATA=/data REPS=5 MAX_N=1000000
CMD ["/opt/nanoflann/docker/run_demo.sh"]
