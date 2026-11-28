from typing import Dict, List


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def plot_learning_curves(curves: Dict[str, List[float]], path: str,
                         title: str = "Prediction accuracy over time", window: int = 1000) -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, values in curves.items():
        ax.plot([(i + 1) * window for i in range(len(values))], values, marker="o",
                markersize=3, label=name)
    ax.set_xlabel("requests processed")
    ax.set_ylabel(f"top-1 accuracy per {window} requests (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_hit_ratio_vs_capacity(rows: List[dict], path: str,
                               title: str = "Cache hit ratio vs cache size") -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    series: Dict[str, Dict[int, float]] = {}
    for row in rows:
        series.setdefault(row["policy"], {})[row["capacity"]] = row["hit_ratio"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for policy, points in series.items():
        capacities = sorted(points)
        style = "--" if policy.startswith("OPT") else "-"
        ax.plot(capacities, [points[c] for c in capacities], style, marker="o", label=policy)
    ax.set_xlabel("cache capacity (pages)")
    ax.set_ylabel("hit ratio (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_policy_bars(rows: List[dict], path: str,
                     title: str = "Top-1 prediction accuracy by workload") -> bool:
    plt = _pyplot()
    if plt is None:
        return False
    workloads = sorted({r["workload"] for r in rows})
    policies = []
    for r in rows:
        if r["policy"] not in policies:
            policies.append(r["policy"])
    width = 0.8 / len(policies)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, policy in enumerate(policies):
        values = [next(r["top1_accuracy"] for r in rows
                       if r["workload"] == w and r["policy"] == policy) for w in workloads]
        ax.bar([x + i * width for x in range(len(workloads))], values, width, label=policy)
    ax.set_xticks([x + width * (len(policies) - 1) / 2 for x in range(len(workloads))])
    ax.set_xticklabels(workloads)
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True
