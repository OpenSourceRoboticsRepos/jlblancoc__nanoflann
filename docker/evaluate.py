#!/usr/bin/env python3
"""Compare the results of run_demo.sh with the numbers in the nanoflann paper.

Usage: evaluate.py <results dir> <nanoflann-benchmark dir> <part> [<part> ...]
Timings are the median over the repetitions (min-max in brackets).
"""
import csv
import glob
import os
import statistics
import sys

OUT, BENCH, PARTS = sys.argv[1], sys.argv[2], sys.argv[3:]
FAILED = []


def rows(path):
    with open(path, encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def runs(pattern):
    return [rows(p) for p in sorted(glob.glob(os.path.join(OUT, pattern)))]


def report(name, ok, text):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {text}")
    if not ok:
        FAILED.append(name)


def in_range(name, value, low, high, paper):
    report(name, low <= value <= high, f"{value:.4g} (paper {paper}, allowed {low:.4g} to {high:.4g})")


def ratio(name, values, paper, factor=2.0, same_winner=False):
    value = statistics.median(values)
    ok = paper / factor <= value <= paper * factor
    if same_winner:
        ok = ok and (value > 1) == (paper > 1)
    report(name, ok, f"{value:.3g} [{min(values):.3g}-{max(values):.3g}] (paper {paper}, factor {factor})")


def check_exact():
    print("Exactness and Table II")
    tab = {}
    for name in ("exact.csv", "churn.csv", "nigh.csv"):
        with open(os.path.join(OUT, name), encoding="ascii") as handle:
            for line in handle:
                cell = line.strip().split(",")
                if cell[0] != "test":
                    tab[tuple(cell[:4])] = float(cell[4])
    ours = [v for k, v in tab.items() if k[3].startswith(("recall_ours", "recall8_ours", "recall_loose"))]
    report("recall ours", min(ours) == 1, f"min {min(ours)} over {len(ours)} cells (paper 1.0)")
    churn = [v for k, v in tab.items() if k[0] == "churn"]
    report("recall under churn", min(churn) == 1, f"min {min(churn)} over {len(churn)} cells (paper: exact)")
    if ("table2", "SO3", "1000000", "speedup") not in tab:
        print("  (N = 1e6 not run: Table II not compared)")
    else:
        paper = {"SO2": (1.0, 1399), "S2": (1.0, 493), "SO3": (0.50, 27.6),
                 "SE3": (0.49, 54.7), "SO3xSO3": (0.26, 8.7)}
        for space, (naive, speedup) in paper.items():
            tol = 0.04 if naive < 1 else 0.005 if space == "SO2" else 0
            key = ("table2", space, "1000000")
            in_range(f"naive recall {space}", tab[key + ("recall_naive",)], naive - tol,
                     min(1, naive + tol), naive)
            ratio(f"speedup {space}", [tab[key + ("speedup",)]], speedup)
            print(f"       speedup {space} with fresh queries: {tab[key + ('speedup_fresh',)]:.3g}")
    for key in [k for k in tab if k[0] == "seam" and k[3] == "recall_naive_mean"]:
        in_range(f"naive recall at the seam N={key[2]}", tab[key], 0.94, 0.99, "0.97/0.99/0.88")
    sign = {k[3]: v for k, v in tab.items() if k[0] in ("signs", "bound")}
    in_range("naive recall, random signs", sign["recall_naive_random"], 0.45, 0.53, 0.49)
    in_range("naive recall, canonical signs", sign["recall_naive_canonical"], 0.97, 1, 0.99)
    times = [v for k, v in sign.items() if k.startswith("t_us_")]
    in_range("time spread over sign conventions", max(times) / min(times), 1, 1.25, "< 1.06")
    ratio("loose / block bound", [sign["ratio_loose_block"]], 30)
    for (_, _, size, metric), value in [i for i in tab.items() if i[0][0] == "nigh"]:
        if metric == "recall_own_metric":
            report(f"nigh exact N={size}", value == 1, f"{value} (paper 1.00)")
        else:
            print(f"       {metric} N={size}: {value} (paper 0.53-0.58)")
    # The paper writes nigh's metric with the full rotation angle; nigh uses half of it.
    best = [tab[("nigh", "SE3", n, "agreement_full_angle")] for n in ("1000", "10000", "100000")]
    report("SE(3) metric agreement (metric as written in the paper)", all(0.50 <= b <= 0.61 for b in best), f"{best} (paper 0.53-0.58)")


def check_lib():
    print("Table III (N = 1e5)")
    data = runs("lib_*.csv")
    report("recall", all(float(r["recall"]) == 1 for d in data for r in d), "all rows 1.00")

    def rat(space, a, b, col):
        out = []
        for run in data:
            val = {r["library"]: float(r[col]) for r in run if r["space"] == space and r["N"] == "100000"}
            out.append(val[a] / val[b])
        return out
    ratio("SO3 query MPNN/ours", rat("SO3", "mpnn", "proposed", "query_us"), 2.98, same_winner=True)
    ratio("SO3 query ours/nigh", rat("SO3", "proposed", "nigh", "query_us"), 6.23, same_winner=True)
    ratio("SE3 query nigh/ours", rat("SE3", "nigh", "proposed", "query_us"), 2.27, same_winner=True)
    ratio("SO3 build nigh/ours", rat("SO3", "nigh", "proposed", "build_ms"), 2.45, same_winner=True)
    ratio("SE3 build nigh/ours", rat("SE3", "nigh", "proposed", "build_ms"), 2.15, same_winner=True)
    ratio("SO3 build MPNN/ours", rat("SO3", "mpnn", "proposed", "build_ms"), 13.5, same_winner=True)


def check_rrt():
    print("RRT* on SE(2)")
    data = [{r["backend"]: r for r in d} for d in runs("rrt_*.csv")]
    report("recall incremental, rebuild",
           all(float(d[b]["recall"]) == 1 for d in data for b in ("incremental", "rebuild")), "1.0")
    in_range("naive recall", float(data[0]["naive-eucl"]["recall"]), 0.9334, 0.9534, 0.9434)
    with open(os.path.join(OUT, "rrt_1.err"), encoding="ascii") as handle:
        agree = float(handle.read().strip().rsplit(" ", 1)[1])
    in_range("agreement with nigh's metric", agree, 0.8245, 0.8445, 0.8345)
    ratio("total rebuild/incremental",
          [float(d["rebuild"]["total_ms"]) / float(d["incremental"]["total_ms"]) for d in data], 108)
    ratio("total incremental/nigh",
          [float(d["incremental"]["total_ms"]) / float(d["nigh"]["total_ms"]) for d in data], 1.7)


def check_loop():
    print("Table IV, KITTI rows (w=15, k=8)")
    data = runs("loop_*.csv")
    prop = [r for d in data for r in d if r["method"] == "proposed"]
    report("recall ours", all(float(r["recall"]) == 1 for r in prop), f"1.0 in {len(prop)} cells")
    paper = {"00": (4541, 0.964, 0.808, 0.989, 19.3 / 2.7), "02": (4661, 0.982, 0.867, 0.994, 19.8 / 3.5),
             "05": (2761, 0.981, 0.853, 0.984, 11.7 / 2.7), "06": (1101, 0.988, 0.486, 0.999, 5.4 / 1.6),
             "08": (4071, 0.920, 0.893, 0.972, 18.6 / 3.6)}
    for seq, (num, canon, cont, rerank, speedup) in paper.items():
        cells = [{r["method"]: r for r in d if (r["seq"], r["wrot"], r["k"]) == (seq, "15", "8")}
                 for d in data]
        report(f"{seq} N", int(cells[0]["brute"]["N"]) == num, f"{cells[0]['brute']['N']} (paper {num})")
        for method, val in (("naive", canon), ("naive_sc", cont), ("rerank", rerank)):
            in_range(f"{seq} {method}", float(cells[0][method]["recall"]), val - 0.005, val + 0.005, val)
        ratio(f"{seq} t_BF/t_KD", [float(c["brute"]["query_us"]) / float(c["proposed"]["query_us"])
                                   for c in cells], round(speedup, 2))
    # Query by query against the result files that the authors published.
    same = total = 0
    for seq in paper:
        for weight in ("5", "15", "50"):
            name = f"perquery_{seq}_w{weight}_k8.csv"
            theirs = rows(os.path.join(BENCH, "loopClosureTests/results", name))
            mine = rows(os.path.join(OUT, "results", name))
            for a, b in zip(theirs, mine):
                for col in ("recall_naive", "recall_naive_sc", "recall_rerank"):
                    same += abs(float(a[col]) - float(b[col])) < 1e-6
                    total += 1
    print(f"       per-query recalls equal to the authors' files: {same} of {total}")


def check_incremental():
    print("Fig. 4, KITTI 00, 80 frames")
    stat = {}
    for path in sorted(glob.glob(os.path.join(OUT, "inc_*.csv"))):
        method = os.path.basename(path)[4:-4].rsplit("_", 1)[0]
        steady = [r for r in rows(path) if r["method"] == method and int(r["frame"]) >= 26]
        upd = [float(r["update_ms"]) for r in steady]
        last = steady[-1]
        stat.setdefault(method, []).append({
            "med": statistics.median(upd),
            "p95": statistics.quantiles(upd, n=20, method="inclusive")[18],
            "query": statistics.median(float(r["query_ms"]) for r in steady) / 0.3,
            "query_mean": statistics.mean(float(r["query_ms"]) for r in steady) / 0.3,
            "live": int(last["live"]), "stored": int(last["phys"]) / int(last["live"]),
            "bytes": int(last["rss_kb_end"]) * 1024 / int(last["live"])})
    for method, vals in stat.items():
        mid = {k: statistics.median(v[k] for v in vals) for k in vals[0]}
        print(f"       {method:12s} update med {mid['med']:.1f} ms, p95 {mid['p95']:.1f} ms, query "
              f"{mid['query']:.2f} us med {mid['query_mean']:.2f} us mean, stored/live "
              f"{mid['stored']:.2f}, {mid['bytes']:.0f} B/live")

    def rat(num, den, key):
        return [a[key] / b[key] for a, b in zip(stat[num], stat[den])]
    sync, asyn, ikd = "inc_b85_d50", "inc_async", "ikd-Tree"
    live = {v["live"] for m in stat.values() for v in m}
    report("live points", live == {4818272}, f"{sorted(live)} (paper data 4818272)")
    ratio("update median ikd/sync", rat(ikd, sync, "med"), 2.8)
    ratio("update median rebuild/sync", rat("rebuild", sync, "med"), 6.5)
    ratio("query forest/sync", rat("forest", sync, "query_mean"), 2.4)
    cut = statistics.median(rat(asyn, sync, "p95"))
    report("async cuts the p95", cut <= 1 / 3, f"async/sync {cut:.3f} (paper 0.13, allowed <= 0.333)")
    cut = statistics.median(rat(asyn, ikd, "p95"))
    report("async p95 below ikd-Tree", cut < 1, f"async/ikd {cut:.3f}")
    in_range("stored/live sync", stat[sync][0]["stored"], 1.15, 1.45, 1.3)
    for method, paper in ((sync, 241), (ikd, 380)):
        in_range(f"bytes per live point {method}", statistics.median(v["bytes"] for v in stat[method]),
                 paper * 0.75, paper * 1.25, paper)


def check_euclidean():
    print("Euclidean comparison (Sec. VI-A)")
    data = rows(os.path.join(OUT, "euclidean.csv"))
    big = {r["library"]: r for r in data if r["dataset"] == "kitti" and r["N"] == "2000000"}
    time = {k: float(r["query_us"]) for k, r in big.items()}
    print("       N=2e6 query us:", {k: round(v, 2) for k, v in time.items()})
    report("recall", all(float(r["recall"]) == 1 for r in big.values()), "all libraries 1.0")
    ratio("query ours/pico_tree", [time["proposed"] / time["pico_tree"]], 1.08, 1.5)
    ratio("query ours/FLANN", [time["proposed"] / time["flann_kdtree"]], 0.99, 1.5)
    ratio("query brute/ours", [time["brute_force"] / time["proposed"]], 3077)
    high = {r["library"]: float(r["query_us"]) for r in data if r["dim"] == "128"}
    report("d=128 order", max(high["hnsw_approx"], high["flann_4rand"]) < high["proposed"]
           < high["brute_force"], str({k: round(v, 1) for k, v in high.items()}))


CHECKS = {"exact": check_exact, "lib": check_lib, "rrt": check_rrt, "loop": check_loop,
          "incremental": check_incremental, "euclidean": check_euclidean}


def main():
    for part in PARTS:
        if part in CHECKS:
            CHECKS[part]()
    detail = f" ({len(FAILED)} checks failed: {'; '.join(FAILED)})" if FAILED else ""
    print(f"[demo] RESULT: {'FAIL' if FAILED else 'PASS'}{detail}; parts: {' '.join(PARTS)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
