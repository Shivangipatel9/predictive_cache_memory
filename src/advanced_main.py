import argparse
import csv
import os

from advanced_workloads import WORKLOAD_NAMES, make_workload
from cache_simulator import evaluate_predictor, sweep_capacities, to_keys
from visualize import plot_hit_ratio_vs_capacity, plot_learning_curves, plot_policy_bars

PREDICT_COLUMNS = ["workload", "policy", "input_accesses", "unique_pages",
                   "unique_domains", "evaluated_predictions", "top1_accuracy",
                   "topk_accuracy", "mrr", "domain_accuracy"]
CACHE_COLUMNS = ["workload", "policy", "capacity", "requests", "hits", "misses",
                 "hit_ratio", "evictions", "prefetch_issued", "prefetch_useful",
                 "prefetch_wasted", "prefetch_precision"]


def _write_csv(path, columns, rows):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _print_predict(result, workload):
    print(f"\n== Prediction quality: {workload} (k={result['k']}) ==")
    print(f"{'policy':<18}{'top-1 %':>9}{'top-k %':>9}{'MRR':>8}{'domain %':>10}")
    for row in result["rows"]:
        print(f"{row['policy']:<18}{row['top1_accuracy']:>9}{str(row['topk_accuracy']):>9}"
              f"{str(row['mrr']):>8}{row['domain_accuracy']:>10}")
    print("top-1 guess came from:", {lvl: s["used"] for lvl, s in result["levels"].items()})


def _print_cache(rows, workload):
    print(f"\n== Cache hit ratio: {workload} ==")
    print(f"{'policy':<22}{'size':>6}{'hit %':>8}{'prefetch':>10}{'useful':>8}{'wasted':>8}")
    for row in rows:
        print(f"{row['policy']:<22}{row['capacity']:>6}{row['hit_ratio']:>8}"
              f"{row['prefetch_issued']:>10}{row['prefetch_useful']:>8}{row['prefetch_wasted']:>8}")


def cmd_predict(args):
    keys = to_keys(make_workload(args.workload, args.length, args.seed))
    result = evaluate_predictor(keys, k=args.k, window=args.window,
                                workload=args.workload)
    _print_predict(result, args.workload)
    if args.csv:
        _write_csv(args.csv, PREDICT_COLUMNS, result["rows"])
        print("saved", args.csv)


def cmd_cache(args):
    keys = to_keys(make_workload(args.workload, args.length, args.seed))
    rows = sweep_capacities(keys, args.capacities, k=args.k, workload=args.workload)
    for capacity in args.capacities:
        _print_cache([r for r in rows if r["capacity"] == capacity], args.workload)
    if args.csv:
        _write_csv(args.csv, CACHE_COLUMNS, rows)
        print("saved", args.csv)


def cmd_demo(args):
    out = args.out
    all_predict_rows, cache_rows = [], []
    for workload in WORKLOAD_NAMES:
        keys = to_keys(make_workload(workload, args.length, 42))
        result = evaluate_predictor(keys, k=3, window=args.window, workload=workload)
        _print_predict(result, workload)
        all_predict_rows.extend(result["rows"])
        if workload == "sessions":
            plot_learning_curves(result["curves"], os.path.join(out, "learning_curve.png"),
                                 "Prediction accuracy over time (sessions)", args.window)
        capacities = [2, 3, 5, 10, 20, 40] if workload.endswith("loop") else [5, 10, 20, 40, 80]
        rows = sweep_capacities(keys, capacities, k=2, workload=workload)
        cache_rows.extend(rows)
        if workload in ("sessions", "domain_loop", "ambiguous_loop"):
            _print_cache([r for r in rows if r["capacity"] == capacities[0 if workload.endswith("loop") else 1]], workload)
            plot_hit_ratio_vs_capacity(rows, os.path.join(out, f"hit_ratio_{workload}.png"),
                                       f"Cache hit ratio vs size ({workload})")
    _write_csv(os.path.join(out, "prediction_results.csv"), PREDICT_COLUMNS, all_predict_rows)
    _write_csv(os.path.join(out, "cache_results.csv"), CACHE_COLUMNS, cache_rows)
    plot_policy_bars(all_predict_rows, os.path.join(out, "policy_comparison.png"))
    print(f"\nCSV files and charts written to {out}/")


def build_parser():
    parser = argparse.ArgumentParser(description="Domain-aware predictive cache simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workload", choices=WORKLOAD_NAMES, default="sessions")
    common.add_argument("--length", type=int, default=20000, help="number of requests")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--k", type=int, default=3, help="top-k size / prefetch size")
    common.add_argument("--csv", help="save results to this CSV file")

    p = sub.add_parser("predict", parents=[common], help="prediction accuracy")
    p.add_argument("--window", type=int, default=1000, help="learning-curve window")
    p.set_defaults(func=cmd_predict)

    c = sub.add_parser("cache", parents=[common], help="cache hit ratio vs cache size")
    c.add_argument("--capacities", type=int, nargs="+", default=[5, 10, 20, 40])
    c.set_defaults(func=cmd_cache)

    d = sub.add_parser("demo", help="run everything, write CSVs and charts")
    d.add_argument("--length", type=int, default=20000)
    d.add_argument("--window", type=int, default=1000)
    d.add_argument("--out", default="docs")
    d.set_defaults(func=cmd_demo)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    arguments.func(arguments)
