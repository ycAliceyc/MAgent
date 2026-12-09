#!/usr/bin/env python3
"""
This script never re-runs the LLM,
never substitutes all catalog features, and never silently drops unknown IDs.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
from collections import Counter

FEATURE_KEYS = ('feature_id', 'individual_feature_id', 'descriptor_id')
LIST_KEYS = ('recommendations', 'selected_features', 'recommended_features',
             'feature_recommendations', 'selected_feature_ids', 'feature_ids')
TARGET_KEYS = ('target', 'target_property', 'property', 'prediction_target')


def _target_matches(doc, target):
    if not isinstance(doc, dict):
        return None
    for key in TARGET_KEYS:
        value = doc.get(key)
        if isinstance(value, str):
            return value.strip().lower() == target.lower()
    return None


def _find_lists(node, path='$', depth=0):
    if depth > 8:
        return
    if isinstance(node, dict):
        for key, val in node.items():
            loc = f'{path}.{key}'
            if key in LIST_KEYS and isinstance(val, list):
                yield loc, val
            elif isinstance(val, (dict, list)):
                yield from _find_lists(val, loc, depth + 1)
    elif isinstance(node, list):
        for i, val in enumerate(node):
            if isinstance(val, (dict, list)):
                yield from _find_lists(val, f'{path}[{i}]', depth + 1)


def _extract_ids(items, location):
    ids = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            fid = item.strip()
        elif isinstance(item, dict):
            fid = next((item[k] for k in FEATURE_KEYS
                        if isinstance(item.get(k), str) and item[k].strip()), None)
            if fid is None:
                # Ignore group-level or scientific-factor-only suggestions.
                continue
            fid = fid.strip()
            selected = item.get('selected', item.get('accepted', True))
            if selected is False:
                continue
        else:
            continue
        if fid and '::' in fid:
            ids.append(fid)
    return list(dict.fromkeys(ids))


def _extract_from_json(doc, target, exact_file=False):
    """Only accept clear recommendation arrays; reject competing candidates."""
    if isinstance(doc, dict):
        match = _target_matches(doc, target)
        if match is False:
            raise ValueError('JSON target differs from requested target')
        # Common per-target wrapper: {"formation_energy": {...}, "band_gap": {...}}
        for wrap in ('results', 'targets', 'reports', 'plans'):
            sub = doc.get(wrap)
            if isinstance(sub, dict) and target in sub:
                doc = sub[target]
                break
        else:
            if target in doc and isinstance(doc[target], (dict, list)):
                doc = doc[target]
    found = []
    for path, items in _find_lists(doc):
        ids = _extract_ids(items, path)
        if ids:
            found.append((path, ids))
    # Avoid accidental use of several distinct recommendation sets.
    distinct = {}
    for path, ids in found:
        distinct.setdefault(tuple(ids), []).append(path)
    if not distinct:
        raise ValueError('No nonempty individual feature_id array found')
    if len(distinct) > 1:
        raise ValueError('Multiple different recommendation arrays detected: '
                         + '; '.join(', '.join(paths) for paths in distinct.values())
                         + '. Pass a direct single-target recommendations file.')
    return list(next(iter(distinct)))


def _load_file(path, target):
    if path.suffix.lower() == '.json':
        with path.open(encoding='utf-8-sig') as f:
            return _extract_from_json(json.load(f), target, exact_file=True)
    if path.suffix.lower() == '.csv':
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError('CSV has no header')
            name = next((x for x in FEATURE_KEYS if x in reader.fieldnames), None)
            if not name:
                raise ValueError(f'CSV must contain one of {FEATURE_KEYS}')
            ids = []
            for r in reader:
                row_target = next((r.get(k) for k in TARGET_KEYS if r.get(k)), None)
                if row_target and row_target.strip().lower() != target.lower():
                    continue
                fid = (r.get(name) or '').strip()
                if fid and '::' in fid:
                    ids.append(fid)
            if not ids:
                raise ValueError('No selected feature IDs in CSV')
            return list(dict.fromkeys(ids))
    raise ValueError('Only JSON and CSV recommendations supported')


def _select_recommendations(experi4_dir, exact_path, target):
    if exact_path:
        src = Path(exact_path)
        if not src.is_file():
            raise FileNotFoundError(src)
        return src, _load_file(src, target)
    root = Path(experi4_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Fig. 4 results directory missing: {root}')
    # Only target-named artifacts: no silent cross-target contamination.
    candidates = sorted(p for p in root.rglob('*') if p.is_file()
                        and p.suffix.lower() in ('.json', '.csv')
                        and target.lower() in p.name.lower()
                        and not any(x in p.name.lower() for x in
                                    ('catalog', 'snapshot', 'failure', 'matrix', 'trace', 'evidence')))
    matches = []
    errors = []
    for p in candidates:
        try:
            matches.append((p, _load_file(p, target)))
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(f'{p}: {exc}')
    # Prefer explicitly LLM-labelled artifacts when both rule-based and LLM outputs exist.
    llm_matches = [m for m in matches if 'llm' in str(m[0]).lower()]
    if len(llm_matches) == 1:
        return llm_matches[0]
    if len(llm_matches) > 1:
        raise ValueError('Several LLM recommendation files match: ' +
                         ', '.join(str(m[0]) for m in llm_matches) +
                         '. Specify --recommendations explicitly.')
    if len(matches) == 1:
        # A single unlabeled artifact is accepted only when Fig. 4's manifest
        # confirms an LLM run; otherwise require the exact file explicitly.
        manifest = root / 'experiment_manifest.json'
        if manifest.is_file():
            try:
                meta = json.loads(manifest.read_text(encoding='utf-8'))
                if meta.get('llm_model') or meta.get('model_name'):
                    return matches[0]
            except (OSError, ValueError):
                pass
        raise ValueError('A recommendation file was found, but its LLM origin is not '
                         'verifiable automatically. Pass --recommendations ' +
                         str(matches[0][0]) + ' if this is the actual Fig. 4 LLM selection.')
    if not matches:
        raise ValueError('No uniquely identifiable Fig. 4 recommendation artifact for '
                         f'{target} found under {root}. Pass --recommendations '
                         'results/fig4/<exact-output-file>.\nInspected:\n' +
                         '\n'.join(errors or [str(p) for p in candidates]))
    raise ValueError('Multiple candidate Fig. 4 recommendation files found: '
                     + ', '.join(str(x[0]) for x in matches)
                     + '. Supply --recommendations with the exact LLM output file.')


def _write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', default='literature', help='Compatibility argument; no retrieval is performed')
    ap.add_argument('--fig4-results', default='results/fig4')
    ap.add_argument('--recommendations', help='Exact Fig. 4 LLM selections file (JSON or CSV)')
    ap.add_argument('--target', required=True)
    ap.add_argument('--input', required=True, help='Materials CSV with formula column')
    ap.add_argument('--output', required=True, help='Output directory')
    ap.add_argument('--allow-lead', action='store_true', help='Disable lead-free formula validation')
    args = ap.parse_args()

    # Supports running from project root with script stored under scripts/.
    here = Path(__file__).resolve().parent
    project = here if (here / 'rag').is_dir() else here.parent
    if not (project / 'rag' / 'feature_catalog.py').exists():
        raise FileNotFoundError(f'Cannot find project rag/feature_catalog.py under {project}')
    sys.path.insert(0, str(project))
    from rag.feature_catalog import FeatureCatalog

    source, feature_ids = _select_recommendations(args.fig4_results, args.recommendations, args.target)
    catalog = FeatureCatalog.discover(include_structure=True, include_molecular=True)
    valid, invalid = catalog.validate_ids(feature_ids)
    if invalid:
        raise ValueError(f'Fig. 4 selected IDs absent from *installed* runtime catalog: {invalid}. '
                         'Check matminer/pymatgen/RDKit versions and catalog configuration; '
                         'do not silently substitute other features.')
    if not valid:
        raise ValueError('No selected executable features')

    csv_file = Path(args.input)
    with csv_file.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'formula' not in reader.fieldnames:
            raise ValueError('Input CSV must have a column named formula')
        rows = list(reader)
    if not rows:
        raise ValueError('Input CSV has no data rows')

    values, failures = catalog.featurize(rows, valid, strict_lead_free=not args.allow_lead)

    # Round numeric feature values to three decimal places
    rounded_values = []
    for val in values:
        new_val = {}
        for k, v in val.items():
            if isinstance(v, (int, float)):
                new_val[k] = round(v, 3)
            else:
                new_val[k] = v
        rounded_values.append(new_val)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # Keep original input fields alongside numeric descriptors for downstream ML.
    out_rows = [{**row, **val} for row, val in zip(rows, rounded_values)]
    columns = list(dict.fromkeys(list(rows[0]) + ['sample_id'] + valid))
    _write_csv(out / 'features.csv', out_rows, columns)
    _write_csv(out / 'failures.csv', failures, ['sample_id', 'feature_id', 'error'])
    _write_csv(out / 'selected_features.csv',
               [catalog.specs[fid].as_dict() for fid in valid],
               ['feature_id', 'feature_label', 'group', 'required_input', 'description'])
    missing = {fid: sum(v.get(fid) is None for v in rounded_values) for fid in valid}
    report = {
        'target': args.target,
        'recommendations_source': str(source),
        'n_samples': len(rows),
        'n_selected_features': len(valid),
        'n_features_with_any_numeric_value': sum(x < len(rows) for x in missing.values()),
        'selected_feature_ids': valid,
        'missing_counts': missing,
        'nonmissing_counts': {fid: len(rows) - n for fid, n in missing.items()},
        'required_input_counts': dict(Counter(catalog.specs[fid].required_input for fid in valid)),
        'failure_count': len(failures),
        'catalog_versions': catalog.versions,
    }
    (out / 'run_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Experi4 -> numeric] target={args.target}; selected={len(valid)}; samples={len(rows)}')
    print(f'[Experi4 -> numeric] source={source}')
    print(f'[Experi4 -> numeric] usable features={report["n_features_with_any_numeric_value"]}/{len(valid)}; failures={len(failures)}')
    print(f'[Experi4 -> numeric] saved to {out}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
