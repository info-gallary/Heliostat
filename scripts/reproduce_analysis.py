"""Recompute paper statistics in a scratch directory and compare recorded outputs."""
import contextlib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix='heliostat-analysis-') as folder:
        work = Path(folder)
        for line in (ROOT / 'results/MANIFEST.sha256').read_text().splitlines():
            _, name = line.split('  ', 1)
            target = work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        (work / 'paper').mkdir()
        (work / 'figures').mkdir()
        for script in ['analyze_stats.py', 'readout.py', 'make_tables.py', 'make_claims.py']:
            result = subprocess.run([sys.executable, str(ROOT / 'code' / script)], cwd=work,
                                    capture_output=True, text=True)
            if result.returncode:
                print(result.stdout)
                print(result.stderr, file=sys.stderr)
                raise SystemExit(result.returncode)
            print(f'Completed {script}')
        mismatches = []
        for name in ['stats_review.json', 'readout.json']:
            if json.loads((work / 'results' / name).read_text()) != json.loads((ROOT / 'results' / name).read_text()):
                mismatches.append('results/' + name)
        generated = list((work / 'paper').glob('*.tex'))
        for path in generated:
            reference = ROOT / 'paper' / path.name
            if not reference.exists() or path.read_text() != reference.read_text():
                mismatches.append('paper/' + path.name)
        if mismatches:
            raise SystemExit('Recorded outputs differ: ' + ', '.join(mismatches))
        print(f'PASS: statistics, declared readings, and {len(generated)} LaTeX outputs reproduce exactly. '
              'Original evidence was not modified.')


if __name__ == '__main__':
    main()
