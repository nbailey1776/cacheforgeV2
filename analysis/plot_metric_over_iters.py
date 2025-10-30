#!/usr/bin/env python3
import argparse
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt


ALLOWED_METRICS: Dict[str, str] = {
    # input -> DB column
    "ipc": "IPC",
    "score": "score",
    "cache_hit_rate": "cache_hit_rate",
    "total_hit_rate": "cache_hit_rate",
    "total": "cache_hit_rate",
    "hr": "cache_hit_rate",
    "load_hit_rate": "load_hit_rate",
    "rfo_hit_rate": "rfo_hit_rate",
    "prefetch_hit_rate": "prefetch_hit_rate",
    "writeback_hit_rate": "writeback_hit_rate",
}

def sanitize_metric(metric: str) -> str:
    key = (metric or "").strip().lower()
    if key not in ALLOWED_METRICS:
        raise ValueError(f"Unknown metric '{metric}'. Allowed: {', '.join(sorted(ALLOWED_METRICS))}")
    return ALLOWED_METRICS[key]

def extract_iter_from_path(cpp_file_path: str) -> Optional[int]:
    """
    Extract 3-digit iteration prefix from a file name like '003_policy.cc'.
    Returns None if not found.
    """
    base = Path(cpp_file_path).name
    m = re.match(r"^(\d+)_", base)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def fetch_metric_series(
    db_path: Path,
    workload: str,
    metric_col: str,
    iter_start: int,
    iter_end: int,
    pick_by: str = "max_score"  # tie-break rule if multiple rows share the same iter
) -> List[Tuple[int, float]]:
    """
    Returns a list of (iteration, metric_value) sorted by iteration.
    Filters to workload and iteration range. If duplicates for an iteration exist,
    keeps the row with the highest 'score' by default.
    """
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(f"""
        SELECT policy, cpp_file_path, {metric_col}, score
        FROM experiments
        WHERE workload = ?
    """, (workload,))
    rows = cur.fetchall()
    conn.close()

    by_iter: Dict[int, Tuple[float, float]] = {}  # iter -> (metric_value, score)
    for policy, path, val, score in rows:
        it = extract_iter_from_path(path or "")
        if it is None:
            continue
        if it < iter_start or it > iter_end:
            continue
        try:
            value = float(val) if val is not None else None
            sc = float(score) if score is not None else float("-inf")
        except Exception:
            continue
        if value is None:
            continue

        # tie-break: keep higher score (or last if pick_by="last")
        if it not in by_iter:
            by_iter[it] = (value, sc)
        else:
            if pick_by == "max_score":
                if sc > by_iter[it][1]:
                    by_iter[it] = (value, sc)
            elif pick_by == "last":
                by_iter[it] = (value, sc)

    series = [(it, by_iter[it][0]) for it in sorted(by_iter.keys())]
    return series

def plot_series(
    series: List[Tuple[int, float]],
    metric_label: str,
    out_path: Optional[Path] = None
) -> None:
    if not series:
        print("[!] No data to plot for the requested range.")
        return

    xs = [it for it, _ in series]
    ys = [val for _, val in series]

    plt.figure(figsize=(11, 5))
    plt.plot(xs, ys, marker="o", linewidth=2.5, color="#4F81F0")
    plt.title(metric_label, fontsize=22, fontweight="bold")
    plt.xlabel("iterations", fontsize=14)
    plt.ylabel(metric_label, fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200)
        print(f"[+] Saved chart to {out_path}")
    else:
        plt.show()

def main():
    ap = argparse.ArgumentParser(description="Plot a metric over iteration range from experiments DB")
    ap.add_argument("--db", type=str, required=True, help="Path to SQLite DB (experiments table)")
    ap.add_argument("--workload", type=str, default="ALL", help="Workload name (default: ALL)")
    ap.add_argument("--metric", type=str, default="cache_hit_rate",
                    help=f"Metric to plot (one of: {', '.join(sorted(ALLOWED_METRICS))})")
    ap.add_argument("--iter_start", type=int, required=True, help="Start iteration (inclusive)")
    ap.add_argument("--iter_end", type=int, required=True, help="End iteration (inclusive)")
    ap.add_argument("--out", type=str, default=None, help="Output image path (e.g., chart.png). If omitted, shows interactively.")
    ap.add_argument("--tie_break", type=str, choices=["max_score", "last"], default="max_score",
                    help="If multiple rows have the same iteration, choose max_score or the last one read")
    args = ap.parse_args()

    metric_col = sanitize_metric(args.metric)
    series = fetch_metric_series(
        db_path=Path(args.db),
        workload=args.workload,
        metric_col=metric_col,
        iter_start=args.iter_start,
        iter_end=args.iter_end,
        pick_by=args.tie_break
    )
    plot_series(series, metric_label=args.metric, out_path=Path(args.out) if args.out else None)

if __name__ == "__main__":
    main()


'''
python plot_metric_over_iters.py --db ../DB/experiment_000.db --workload ALL --metric IPC --iter_start 0 --iter_end 10 --out charts/chart.png
'''