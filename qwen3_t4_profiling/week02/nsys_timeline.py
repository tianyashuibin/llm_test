"""Parse a Nsight Systems sqlite export into a kernel timeline and module map.

Input can be an existing .sqlite file or a .nsys-rep (exported with
`nsys export --type sqlite` when nsys is available).

Outputs:
- kernels CSV: start_ms, end_ms, duration_ms, gap_before_ms, kernel, nvtx_range
- summary JSON: totals, GPU idle/gap statistics, per-NVTX-range kernel time,
  top kernels by total GPU time, and per-kernel count.

Usage:
    python nsys_timeline.py --sqlite ../results/week02/modules_fp16.sqlite \
        --out-prefix ../results/week02/timeline_fp16
    python nsys_timeline.py --nsys-rep ../results/week02/modules_fp16.nsys-rep \
        --out-prefix ../results/week02/timeline_fp16
"""

import argparse
import csv
import json
import sqlite3
import subprocess
from pathlib import Path


def table_columns(con, table):
    return [row[1] for row in con.execute(f"PRAGMA table_info({table})")]


def find_table(con, preferred, fallback_substrings):
    names = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )]
    if preferred in names:
        return preferred
    for name in names:
        low = name.lower()
        if all(sub in low for sub in fallback_substrings):
            return name
    return None


def load_strings(con):
    table = find_table(con, "StringIds", ["string"])
    if table is None:
        return {}
    return {row[0]: row[1] for row in con.execute(f"SELECT id, value FROM {table}")}


def export_sqlite(nsys_rep, out_sqlite):
    out_sqlite = Path(out_sqlite)
    out_sqlite.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nsys",
        "export",
        "--type",
        "sqlite",
        "--force-overwrite",
        "true",
        "--output",
        str(out_sqlite.with_suffix("")),
        str(nsys_rep),
    ]
    subprocess.run(cmd, check=True)
    produced = out_sqlite.with_suffix(".sqlite")
    if not produced.exists() and out_sqlite.exists():
        produced = out_sqlite
    return produced


def parse_sqlite(sqlite_path):
    con = sqlite3.connect(str(sqlite_path))
    con.row_factory = sqlite3.Row
    strings = load_strings(con)

    kernel_table = find_table(con, "CUPTI_ACTIVITY_KIND_KERNEL", ["kernel"])
    if kernel_table is None:
        raise RuntimeError("no kernel activity table found in sqlite")
    kcols = table_columns(con, kernel_table)
    name_col = None
    for cand in ("demangledName", "shortName", "nameId"):
        if cand in kcols:
            name_col = cand
            break
    if name_col is None:
        raise RuntimeError(f"no kernel name column in {kernel_table}: {kcols}")

    def name_of(value):
        if isinstance(value, int):
            return strings.get(value, f"<id {value}>")
        return str(value)

    # Runtime launch events correlate to kernels via correlationId; used to
    # attach the active NVTX range at launch time.
    runtime_by_corr = {}
    runtime_table = find_table(con, "CUPTI_ACTIVITY_KIND_RUNTIME", ["runtime"])
    if runtime_table is not None:
        rcols = table_columns(con, runtime_table)
        if "correlationId" in rcols and "start" in rcols:
            tid_col = next(
                (c for c in ("globalTid", "threadId") if c in rcols), None
            )
            for row in con.execute(
                f"SELECT correlationId, start, end"
                + (f", {tid_col}" if tid_col else "")
                + f" FROM {runtime_table}"
            ):
                runtime_by_corr[row["correlationId"]] = {
                    "start": row["start"],
                    "end": row["end"],
                    "tid": row[tid_col] if tid_col else None,
                }

    nvtx_ranges = []
    nvtx_table = find_table(con, "NVTX_EVENTS", ["nvtx"])
    if nvtx_table is not None:
        ncols = table_columns(con, nvtx_table)
        text_col = "text" if "text" in ncols else None
        text_id_col = "textId" if "textId" in ncols else None
        tid_col = next(
            (c for c in ("globalTid", "threadId") if c in ncols), None
        )
        if "start" in ncols and "end" in ncols:
            for row in con.execute(
                f"SELECT start, end"
                + (f", {text_col}" if text_col else "")
                + (f", {text_id_col}" if text_id_col else "")
                + (f", {tid_col}" if tid_col else "")
                + f" FROM {nvtx_table} WHERE end IS NOT NULL AND end > start"
            ):
                text = row[text_col] if text_col else None
                if not text and text_id_col:
                    text = strings.get(row[text_id_col])
                if not text:
                    continue
                nvtx_ranges.append(
                    {
                        "start": row["start"],
                        "end": row["end"],
                        "name": text,
                        "tid": row[tid_col] if tid_col else None,
                    }
                )

    def active_nvtx(time_ns, tid):
        best = None
        for rng in nvtx_ranges:
            if not (rng["start"] <= time_ns <= rng["end"]):
                continue
            if tid is not None and rng["tid"] is not None and rng["tid"] != tid:
                continue
            if best is None or (rng["end"] - rng["start"]) < (
                best["end"] - best["start"]
            ):
                best = rng
        return best["name"] if best else None

    kernels = []
    for row in con.execute(
        f"SELECT start, end, {name_col} AS kname, correlationId FROM {kernel_table}"
        + (" ORDER BY start" if "start" in kcols else "")
    ):
        if row["start"] is None or row["end"] is None:
            continue
        runtime = runtime_by_corr.get(row["correlationId"])
        launch_time = runtime["start"] if runtime else row["start"]
        tid = runtime["tid"] if runtime else None
        kernels.append(
            {
                "start_ns": row["start"],
                "end_ns": row["end"],
                "duration_ns": row["end"] - row["start"],
                "name": name_of(row["kname"]),
                "nvtx_range": active_nvtx(launch_time, tid),
            }
        )
    kernels.sort(key=lambda k: k["start_ns"])
    con.close()
    return kernels


def summarize(kernels, top_n=20):
    if not kernels:
        return {"kernel_count": 0}
    first_start = kernels[0]["start_ns"]
    last_end = max(k["end_ns"] for k in kernels)
    total_kernel_ns = sum(k["duration_ns"] for k in kernels)
    gap_total_ns = 0
    prev_end = first_start
    by_name = {}
    by_nvtx = {}
    for k in kernels:
        gap = max(0, k["start_ns"] - prev_end)
        k["gap_before_ns"] = gap
        gap_total_ns += gap
        prev_end = max(prev_end, k["end_ns"])
        n = by_name.setdefault(
            k["name"], {"kernel": k["name"], "count": 0, "total_ns": 0}
        )
        n["count"] += 1
        n["total_ns"] += k["duration_ns"]
        label = k["nvtx_range"] or "(none)"
        g = by_nvtx.setdefault(
            label,
            {"nvtx_range": label, "count": 0, "total_ns": 0},
        )
        g["count"] += 1
        g["total_ns"] += k["duration_ns"]

    span_ns = last_end - first_start
    top = sorted(by_name.values(), key=lambda x: -x["total_ns"])[:top_n]
    return {
        "kernel_count": len(kernels),
        "span_ms": span_ns / 1e6,
        "total_kernel_ms": total_kernel_ns / 1e6,
        "gpu_gap_ms": gap_total_ns / 1e6,
        "gpu_gap_pct_of_span": (gap_total_ns / span_ns * 100.0) if span_ns else 0.0,
        "top_kernels": [
            {
                "kernel": t["kernel"],
                "count": t["count"],
                "total_ms": t["total_ns"] / 1e6,
                "avg_ms": t["total_ns"] / t["count"] / 1e6,
                "pct_of_kernel_time": (
                    t["total_ns"] / total_kernel_ns * 100.0
                    if total_kernel_ns
                    else 0.0
                ),
            }
            for t in top
        ],
        "by_nvtx_range": [
            {
                "nvtx_range": v["nvtx_range"],
                "count": v["count"],
                "total_ms": v["total_ns"] / 1e6,
                "pct_of_kernel_time": (
                    v["total_ns"] / total_kernel_ns * 100.0
                    if total_kernel_ns
                    else 0.0
                ),
            }
            for v in sorted(
                by_nvtx.values(), key=lambda x: -x["total_ns"]
            )
        ],
    }


def write_outputs(kernels, summary, out_prefix):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    json_path = out_prefix.with_suffix(".json")
    first_start = kernels[0]["start_ns"] if kernels else 0
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "start_ms",
                "end_ms",
                "duration_ms",
                "gap_before_ms",
                "kernel",
                "nvtx_range",
            ]
        )
        for k in kernels:
            writer.writerow(
                [
                    f"{(k['start_ns'] - first_start) / 1e6:.6f}",
                    f"{(k['end_ns'] - first_start) / 1e6:.6f}",
                    f"{k['duration_ns'] / 1e6:.6f}",
                    f"{k.get('gap_before_ns', 0) / 1e6:.6f}",
                    k["name"],
                    k["nvtx_range"] or "",
                ]
            )
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return csv_path, json_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sqlite", type=Path)
    source.add_argument("--nsys-rep", type=Path)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args(argv)

    sqlite_path = args.sqlite
    if args.nsys_rep is not None:
        sqlite_path = export_sqlite(args.nsys_rep, args.out_prefix.with_suffix(".sqlite"))
    kernels = parse_sqlite(sqlite_path)
    summary = summarize(kernels, top_n=args.top)
    csv_path, json_path = write_outputs(kernels, summary, args.out_prefix)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
