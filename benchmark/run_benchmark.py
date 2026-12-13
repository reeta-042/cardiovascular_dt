"""CLI entrypoint for CardioSynx dual-model benchmark evaluation.

Examples:
    python -m benchmark.run_benchmark --suite all
    python -m benchmark.run_benchmark --suite mimic_bp_calfree mimic_bp_calbased
    python -m benchmark.run_benchmark --suite cohort_v1
    python -m benchmark.run_benchmark --suite pwdb --data-path data/external/pwdb.npz
    python -m benchmark.run_benchmark --suite pulsedb_calfree --data-path data/external/pulsedb_calfree.npz
    python -m benchmark.run_benchmark --suite pulsedb_calbased --data-path data/external/pulsedb_calbased.npz
    python -m benchmark.run_benchmark --suite hardware --data-path data/hardware_pilot/manifest.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from benchmark.adapters import (
    DEFAULT_VITALDB_TEST,
    load_cohort_v1,
    load_hardware_pilot,
    load_mimic_bp_calbased,
    load_mimic_bp_calfree,
    load_pulsedb_npz,
    load_pwdb_npz,
    load_vitaldb_calfree,
    load_vitaldb_ehr_calbased,
)
from benchmark.runner import (
    build_run_report,
    evaluate_dataset,
    render_markdown_report,
    write_report_files,
)
from benchmark.schema import BenchmarkDataset

BUILTIN_SUITES = ("mimic_bp_calfree", "mimic_bp_calbased", "cohort_v1")
ALL_CHOICES = (
    "all",
    "mimic_bp_calfree",
    "mimic_bp_calbased",
    "cohort_v1",
    "vitaldb_calfree",
    "vitaldb_ehr_calbased",
    "pwdb",
    "pulsedb_calfree",
    "pulsedb_calbased",
    "hardware",
)


def _load_suite(name: str, data_path: str | None) -> BenchmarkDataset:
    if name == "mimic_bp_calfree":
        return load_mimic_bp_calfree(data_path) if data_path else load_mimic_bp_calfree()
    if name == "mimic_bp_calbased":
        return load_mimic_bp_calbased(data_path) if data_path else load_mimic_bp_calbased()
    if name == "cohort_v1":
        return load_cohort_v1(data_path) if data_path else load_cohort_v1()
    if name == "vitaldb_calfree":
        return load_vitaldb_calfree(data_path) if data_path else load_vitaldb_calfree()
    if name == "vitaldb_ehr_calbased":
        return load_vitaldb_ehr_calbased(data_path) if data_path else load_vitaldb_ehr_calbased()
    if name == "pwdb":
        if not data_path:
            raise ValueError("--data-path is required for suite 'pwdb'")
        return load_pwdb_npz(data_path)
    if name == "pulsedb_calfree":
        if not data_path:
            raise ValueError("--data-path is required for suite 'pulsedb_calfree'")
        return load_pulsedb_npz(data_path, mode="calfree")
    if name == "pulsedb_calbased":
        if not data_path:
            raise ValueError("--data-path is required for suite 'pulsedb_calbased'")
        return load_pulsedb_npz(data_path, mode="calbased")
    if name == "hardware":
        if not data_path:
            raise ValueError("--data-path is required for suite 'hardware'")
        return load_hardware_pilot(data_path)
    raise ValueError(f"Unknown suite: {name!r}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run standards-grade CardioSynx benchmarks across both models."
    )
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["all"],
        choices=ALL_CHOICES,
        help="One or more benchmark suites to run (default: all built-in suites).",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path to external dataset (.npz or hardware manifest .csv) or custom split dir.",
    )
    parser.add_argument(
        "--max-patients",
        type=int,
        default=0,
        help="Optional cap on unique patients for fast dry runs (0 = full split).",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=400,
        help="Bootstrap resamples for 95%% CIs (default: 400).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path("artifacts") / "benchmarks"),
        help="Output directory for JSON and Markdown reports (gitignored).",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional label appended to output report filenames.",
    )
    parser.add_argument(
        "--fail-on-leakage",
        action="store_true",
        help="Exit non-zero if train/test patient overlap is detected.",
    )
    args = parser.parse_args(argv)

    requested: List[str] = []
    for item in args.suite:
        if item == "all":
            suites_to_add = list(BUILTIN_SUITES)
            if DEFAULT_VITALDB_TEST.exists():
                suites_to_add.extend(["vitaldb_calfree", "vitaldb_ehr_calbased"])
            for b in suites_to_add:
                if b not in requested:
                    requested.append(b)
        elif item not in requested:
            requested.append(item)

    if len(requested) > 1 and args.data_path and any(
        s in ("pwdb", "pulsedb_calfree", "pulsedb_calbased", "hardware") for s in requested
    ):
        parser.error("Run external suites one at a time when supplying --data-path.")

    suite_results = []
    leakage_found = False
    for name in requested:
        ds = _load_suite(name, args.data_path)
        if args.max_patients > 0:
            ds = ds.subset_patients(args.max_patients)
        res = evaluate_dataset(ds, n_boot=args.n_boot)
        if res["leakage_check"].get("leakage_detected"):
            leakage_found = True
        suite_results.append(res)

    report = build_run_report(suite_results)
    paths = write_report_files(report, out_dir=args.out_dir, tag=args.tag)

    md = render_markdown_report(report)
    try:
        sys.stdout.write(md)
    except UnicodeEncodeError:
        sys.stdout.write(md.encode("ascii", errors="replace").decode("ascii"))
    print(f"\nSaved JSON report : {paths['json']}")
    print(f"Saved MD report   : {paths['markdown']}")
    print(f"Updated latest    : {paths['latest_markdown']}")

    if args.fail_on_leakage and leakage_found:
        print("ERROR: patient leakage detected across train/test splits!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
