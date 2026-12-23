"""Search saved CNN/SV35 training stages locally, including legacy runs and incomplete stages."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
ROOTS = [BASE / 'runs' / name for name in ('cnn_p4_sv35', 'cnn_p4_sv35_nocap')]
FIELDS = ('protocol suffix_protocol seed arm model code variant budget_arm stage objective ridge '
          'power scale sv od_input jitter random_mirror mirror soft c2 relative steps offset pairs '
          'views total_views target parameters plan schedule parent').split()
OUTPUTS = ('final.pt', 'train_scores.csv', 'val_scores.csv', 'test_scores.csv')


def paths():
    for root in ROOTS:
        yield from sorted({p.parent for name in ('result.json', 'config.json') for p in root.rglob(name)})


def entry(folder):
    path = folder / 'result.json'
    complete = path.is_file()
    record = json.loads((path if complete else folder / 'config.json').read_text())
    config = record.get('config', record)
    row = dict(path=folder.relative_to(BASE).as_posix(), status='result' if complete else 'config_only')
    for field in FIELDS:
        val = config.get(field, config.get(field + '_sha256', ''))
        row[field] = val if isinstance(val, (str, int, float)) else ''
    files = record.get('files', {})
    for name in OUTPUTS:
        legacy = 'checkpoint' if name == 'final.pt' else Path(name).stem
        row[name] = int((folder / name).is_file())
        row[name + '_sha256'] = files.get(name, record.get(legacy + '_sha256', ''))
    return row


def check(row):
    for name in OUTPUTS:
        digest = row[name + '_sha256']
        if not digest:
            continue
        path = BASE / row['path'] / name
        if not row[name]:
            yield 'missing', path
            continue
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        yield ('ok' if digest == actual else 'mismatch'), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--find', nargs='+', default=[], help='AND terms, case insensitive, e.g. readout/U heteroscedastic_bt')
    parser.add_argument('--write', action='store_true', help='Refresh the full CSV in runs/cnn_p4_sv35')
    parser.add_argument('--check', action='store_true', help='Check recorded SHA256 of each matched weight and score table')
    args = parser.parse_args()
    rows = list(map(entry, paths()))
    if not rows:
        parser.error('No local stage records found')
    if args.write:
        dest = ROOTS[0] / 'experiment_index.csv'
        with dest.open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f'Wrote {dest.relative_to(BASE)}')
    matched = [r for r in rows if all(s.lower() in '\t'.join(map(str, r.values())).lower() for s in args.find)]
    if args.find:
        for r in matched:
            print(*(r[k] for k in ('path', 'status', 'objective', 'variant', 'budget_arm', 'total_views')),
                  'files=' + ','.join(name for name in OUTPUTS if r[name]), sep='\t')
    print(f"{len(matched)} stages, {sum(r['status']=='result' for r in matched)} results, "
          f"{sum(r['final.pt'] for r in matched)} final.pt files")
    if args.check:
        counts = dict(ok=0, missing=0, mismatch=0)
        for row in matched:
            for status, path in check(row):
                counts[status] += 1
                if status != 'ok':
                    print(status, path.relative_to(BASE), file=sys.stderr)
        print('Recorded file hashes:', counts)
        if counts['missing'] or counts['mismatch']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
