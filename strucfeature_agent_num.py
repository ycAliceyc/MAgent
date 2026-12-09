#!/usr/bin/env python3
"""
Compute numeric feature values for Fig5 recommendations (formula + CIF/structure_path features).
With --cif-root: CSV structure_path stores short names, full path = cif_root / short_name.
Verbose error version: log CIF missing, parse errors, per-feature exceptions, full trace.
"""
from __future__ import annotations
import argparse
import csv
import json
import traceback
from pathlib import Path
import sys
from collections import Counter

FEATURE_KEYS = ('feature_id', 'individual_feature_id', 'descriptor_id')
TARGET_KEYS = ('target', 'target_property', 'property', 'prediction_target')


def _load_fig6_recommendations(csv_path: Path, target: str):
    if not csv_path.exists():
        raise FileNotFoundError(f"Fig6 recommendations csv not found: {csv_path}")
    feature_ids = []
    with csv_path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader, start=2):
            row_target = None
            for k in TARGET_KEYS:
                v = row.get(k, "").strip()
                if v:
                    row_target = v
                    break
            if row_target is None:
                print(f"[WARN] row {row_idx}: cannot resolve target, skip")
                continue
            if row_target.strip().lower() != target.lower():
                continue
            fid = row.get("feature_id", "").strip()
            if fid and "::" in fid:
                feature_ids.append(fid)
    feature_ids = list(dict.fromkeys(feature_ids))
    if not feature_ids:
        raise ValueError(f"No feature_ids found for target={target} in {csv_path}")
    return feature_ids


def _write_csv(path: Path, rows, columns):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _check_cif_path(row: dict, sample_idx: int, cif_root: Path) -> tuple[bool, str, Path]:
    sp = row.get("structure_path", "").strip()
    if not sp:
        return False, "structure_path is empty", Path()
    full_p = (cif_root / sp).resolve()
    if not full_p.exists():
        return False, f"CIF file not found: {full_p}", full_p
    if not full_p.is_file():
        return False, f"structure_path is not a file: {full_p}", full_p
    return True, "", full_p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fig6-csv', required=True,
                    help="Path to fig6 individual_recommendations.csv (formula + CIF run)")
    ap.add_argument('--target', required=True, help="Target property e.g. formation_energy / bandgap")
    ap.add_argument('--input', required=True,
                    help="Input materials CSV: must contain columns `formula` AND `structure_path` (short name)")
    ap.add_argument('--output', required=True, help="Output directory")
    ap.add_argument('--cif-root', required=True,
                    help="Root folder for CIF files, e.g. /root/Pbfree/demo/strucdatat")
    ap.add_argument('--allow-lead', action='store_true', help='Disable lead‑free formula validation')
    ap.add_argument('--verbose', action='store_true', help='Print per-sample / per-feature exception trace')
    args = ap.parse_args()

    cif_root = Path(args.cif_root).resolve()
    if not cif_root.is_dir():
        raise NotADirectoryError(f"--cif-root is not a valid directory: {cif_root}")

    here = Path(__file__).resolve().parent
    project = here if (here / 'rag').is_dir() else here.parent
    if not (project / 'rag' / 'feature_catalog.py').exists():
        raise FileNotFoundError(f'Cannot find project rag/feature_catalog.py under {project}')
    sys.path.insert(0, str(project))
    from rag.feature_catalog import FeatureCatalog
    print("---------------------Let's get started!-------------------------")
    print(f"[STEP 1] Load Fig6 recommendations for target = {args.target}")
    feature_ids = _load_fig6_recommendations(Path(args.fig6_csv), args.target)
    print(f"         Raw recommended features: {len(feature_ids)}")

    print(f"[STEP 2] Initialize FeatureCatalog with include_structure=True")
    catalog = FeatureCatalog.discover(include_structure=True, include_molecular=True)
    valid, invalid = catalog.validate_ids(feature_ids)
    if invalid:
        raise ValueError(
            f'Fig6 selected IDs absent from runtime catalog: {invalid}.\n'
            'Check matminer/pymatgen versions, feature catalog version.'
        )
    if not valid:
        raise ValueError('No valid executable features after catalog validation')
    print(f"         Valid executable features: {len(valid)}")

    print(f"[STEP 3] Read input materials CSV, cif_root = {cif_root}")
    csv_in = Path(args.input)
    with csv_in.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("Input CSV empty header")
        req_cols = {"formula", "structure_path"}
        missing_cols = req_cols - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"Input CSV missing required columns: {missing_cols}")
        material_rows = list(reader)
    if not material_rows:
        raise ValueError("Input CSV has zero data rows")
    print(f"         Total samples: {len(material_rows)}")

    # Pre-check CIF paths
    pre_failures = []
    for idx, row in enumerate(material_rows):
        ok, msg, full_p = _check_cif_path(row, idx, cif_root)
        if not ok:
            pre_failures.append({
                "sample_id": idx,
                "feature_id": None,
                "cif_path": str(full_p),
                "exc_type": "PreCheckError",
                "exc_msg": msg,
                "traceback": "",
            })
        else:
            row["structure_path"] = str(full_p)

    if pre_failures:
        print(f"[WARN] {len(pre_failures)} samples fail CIF pre-check, will be marked in failures.csv")

    print(f"[STEP 4] Start featurization")
    failures = pre_failures.copy()

    try:
        raw_vals, raw_fail = catalog.featurize(
            material_rows,
            valid,
            strict_lead_free=not args.allow_lead
        )
    except Exception as e:
        print("\n[FATAL] catalog.featurize raised uncaught exception:")
        traceback.print_exc()
        raise

    # Round numeric feature values to three decimal places
    rounded_values = []
    for val in raw_vals:
        new_val = {}
        for k, v in val.items():
            if isinstance(v, (int, float)):
                new_val[k] = round(v, 3)
            else:
                new_val[k] = v
        rounded_values.append(new_val)

    for fr in raw_fail:
        exc = fr.get("exception")
        exc_type = type(exc).__name__ if exc else "Unknown"
        exc_msg = str(exc) if exc else fr.get("error", "")
        tb = ""
        if args.verbose and exc is not None:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        failures.append({
            "sample_id": fr.get("sample_id"),
            "feature_id": fr.get("feature_id"),
            "cif_path": fr.get("cif_path", ""),
            "exc_type": exc_type,
            "exc_msg": exc_msg,
            "traceback": tb,
        })

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_rows = [{**row, **val} for row, val in zip(material_rows, rounded_values)]
    columns = list(dict.fromkeys(list(material_rows[0]) + valid))

    _write_csv(out_dir / "features.csv", out_rows, columns)
    _write_csv(
        out_dir / "failures.csv",
        failures,
        ["sample_id", "feature_id", "cif_path", "exc_type", "exc_msg", "traceback"]
    )
    _write_csv(
        out_dir / "selected_features.csv",
        [catalog.specs[fid].as_dict() for fid in valid],
        ["feature_id", "feature_label", "group", "required_input", "description"]
    )

    missing = {fid: sum(v.get(fid) is None for v in rounded_values) for fid in valid}
    report = {
        "target": args.target,
        "recommendations_source": str(Path(args.fig6_csv).resolve()),
        "n_samples": len(material_rows),
        "n_selected_features": len(valid),
        "n_features_with_any_numeric_value": sum(x < len(material_rows) for x in missing.values()),
        "selected_feature_ids": valid,
        "missing_counts": missing,
        "nonmissing_counts": {fid: len(material_rows) - n for fid, n in missing.items()},
        "required_input_counts": dict(Counter(catalog.specs[fid].required_input for fid in valid)),
        "failure_count": len(failures),
        "catalog_versions": catalog.versions,
    }
    (out_dir / "run_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n[DONE] outputs saved → {out_dir.resolve()}")
    print(f"       usable samples: {len(material_rows)}, failures: {len(failures)}")


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
