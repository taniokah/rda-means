#!/usr/bin/env python3
"""Verify original archive SHA-256 and extract existing per-series five-seed tables.
No re-fitting or harmonization of selection policy is performed.
"""
import argparse, csv, hashlib, io, json, zipfile
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'manifest.json').read_text())
    pending = []
    for spec in manifest['series']:
        path = args.archives / spec['archive']
        require(sha256(path) == spec['sha256'], f'Archive hash mismatch: {path}')
        with zipfile.ZipFile(path) as z, z.open(spec['member']) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding='utf-8', newline=''))
            fields = reader.fieldnames
            rows = list(reader)
        require(len(rows) == spec['row_count'], f"Row count mismatch: {spec['id']}")
        require(sorted({int(r['seed']) for r in rows}) == spec['source_seeds'], 'Source seeds differ')
        require(len({r['dataset'] for r in rows}) == spec['dataset_count'], 'Dataset count differs')
        selected = [r for r in rows if int(r['seed']) in spec['selected_seeds']]
        require(len(selected) == spec['selected_row_count'], 'Selected row count differs')
        pending.append((spec, fields, selected))
    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    for spec, fields, rows in pending:
        target = args.out / (spec['id'] + '_fixed5.csv')
        with target.open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        report.append({'series': spec['id'], 'archive_sha256': spec['sha256'], 'seeds': spec['selected_seeds'], 'rows': len(rows), 'output_sha256': sha256(target)})
        print(f"PASS {spec['id']}: {len(rows)} rows")
    (args.out / 'extraction_audit.json').write_text(json.dumps(report, indent=2) + '\n')

if __name__ == '__main__':
    main()
