"""Verify locally downloaded third-party raw datasets against SHA-256 fingerprints.

Strictly read-only on all input files. Never passes missing or mismatched files.
Exit code 0 only if every selected file is present and matches expected byte size and SHA-256.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oryx-dir", type=Path, help="Path to extracted oryx_a1 directory (containing uav1_to_*/Data/*.h5)")
    p.add_argument("--aerpaw-dir", type=Path, help="Path to extracted AERPAW inner DATASET directory (a2a.csv, .npz, .sigmf-*)")
    p.add_argument("--flight-logs", type=Path, help="Path to Dryad Flocking flight_logs.zip")
    p.add_argument("--amazon-zip", type=Path, help="Optional path to Amazon_Precision_GNSS_trajectories.zip")
    p.add_argument("--zurich-zip", type=Path, help="Optional path to Zurich AGZ_subset.zip")
    p.add_argument("--out", type=Path, required=True, help="New JSON output report path (must not exist)")
    a = p.parse_args()

    if a.out.exists():
        p.error("Output path must not already exist")
    if not any([a.oryx_dir, a.aerpaw_dir, a.flight_logs, a.amazon_zip, a.zurich_zip]):
        p.error("Provide at least one dataset path (--oryx-dir, --aerpaw-dir, --flight-logs, --amazon-zip, or --zurich-zip)")

    fp_path = Path(__file__).resolve().parent / "raw_fingerprints.csv"
    rows = list(csv.DictReader(fp_path.open(newline="", encoding="utf-8")))

    results = []
    for r in rows:
        ds = r["dataset"]
        if ds == "Oryx":
            if a.oryx_dir is None:
                continue
            target = a.oryx_dir / r["scope"] / "Data" / r["filename"]
        elif ds == "AERPAW":
            if a.aerpaw_dir is None:
                continue
            target = a.aerpaw_dir / r["filename"]
        elif ds == "Dryad flocking":
            if a.flight_logs is None:
                continue
            target = a.flight_logs
        elif ds == "Amazon Precision GNSS":
            if a.amazon_zip is None:
                continue
            target = a.amazon_zip
        elif ds == "Zurich Urban MAV":
            if a.zurich_zip is None:
                continue
            target = a.zurich_zip
        else:
            continue

        entry = {
            **r,
            "verified": False,
            "current_bytes": None,
            "current_sha256": None,
            "status": "MISSING",
        }
        if target.is_file():
            try:
                entry["current_bytes"] = target.stat().st_size
                entry["current_sha256"] = sha256_file(target)
                size_ok = (not r["expected_bytes"]) or (entry["current_bytes"] == int(r["expected_bytes"]))
                sha_ok = entry["current_sha256"] == r["expected_sha256"]
                entry["verified"] = bool(size_ok and sha_ok)
                entry["status"] = "MATCH" if entry["verified"] else "MISMATCH"
            except OSError:
                entry["status"] = "UNREADABLE"
        results.append(entry)

    matched = sum(1 for x in results if x["verified"])
    report = {
        "matched": matched,
        "checked": len(results),
        "all_verified": bool(results) and matched == len(results),
        "rows": results,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(f"MATCH {matched} of {len(results)}")
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
