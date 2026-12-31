#!/bin/bash
# Runs the selected parts, stores their output in $OUT and evaluates it.
# PARTS: tests exact lib rrt loop incremental euclidean
set -eo pipefail
B=/opt/build
HERE="$(cd "$(dirname "$0")" && pwd)"
KITTI=0
[ -f "$DATA/poses/00.txt" ] && KITTI=1
if [ -z "$PARTS" ]; then
  PARTS="tests exact lib rrt"
  [ "$KITTI" = 1 ] && PARTS="$PARTS loop incremental euclidean"
fi
for part in $PARTS; do
  echo "[demo] === $part  load: $(cut -d' ' -f1-3 /proc/loadavg)"
  start=$SECONDS
  case "$part" in
    tests) $B/tests/bin/nanoflann_unit_tests > "$OUT/tests.log"; tail -3 "$OUT/tests.log" ;;
    exact)
      $B/verify_exact "$MAX_N" "$REPS" | tee "$OUT/exact.csv"
      $B/verify_incremental | tee "$OUT/churn.csv"
      $B/verify_nigh | tee "$OUT/nigh.csv" ;;
    lib)
      for r in $(seq "$REPS"); do $B/manifoldLibTests/bench_manifold > "$OUT/lib_$r.csv"; done
      cat "$OUT/lib_1.csv" ;;
    rrt)
      for r in $(seq "$REPS"); do
        $B/rrtTests/bench_rrt_se2 20000 > "$OUT/rrt_$r.csv" 2> "$OUT/rrt_$r.err"
      done
      cat "$OUT/rrt_1.csv" "$OUT/rrt_1.err" ;;
    loop)
      mkdir -p "$OUT/results"
      python3 "$HERE/kitti_to_tum.py" "$DATA/poses" "$OUT" 00 02 05 06 08
      for r in $(seq "$REPS"); do
        (cd "$OUT" && $B/loopClosureTests/bench_loopclosure "$OUT" 00 02 05 06 08) > "$OUT/loop_$r.csv"
      done
      grep ',15,8,' "$OUT/loop_1.csv" ;;
    incremental)
      # One process per method, so that the memory figures are separate.
      for r in $(seq "$REPS"); do
        for m in forest rebuild inc_b85_d50 inc_async ikd-Tree; do
          KITTI_BASE_DIR="$DATA" KITTI_SEQ=00 BENCH_ONLY="$m" \
            $B/incrementalTests/benchmark_incremental 80 60 1.5 300 "$OUT/inc_${m}_$r.csv" \
            | grep -E "^(Source|$m )"
        done
      done ;;
    euclidean) $B/multiLibTests/bench "$DATA/sequences/00" | tee "$OUT/euclidean.csv" ;;
    *) echo "unknown part $part"; exit 2 ;;
  esac
  echo "[demo] === $part done in $((SECONDS - start)) s  load: $(cut -d' ' -f1-3 /proc/loadavg)"
done
python3 "$HERE/evaluate.py" "$OUT" /opt/bench $PARTS
