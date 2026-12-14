"""Build a separate review-code ZIP from an explicit allowlist; inspect before submission."""
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    names = [*ROOT.glob('code/*.py'), ROOT / 'baselines/tdmpc2_run.py',
             ROOT / 'requirements.txt', ROOT / 'requirements-analysis.txt']
    for line in (ROOT / 'results/MANIFEST.sha256').read_text().splitlines():
        _, name = line.split('  ', 1)
        names.append(ROOT / name)
    readme = '''# Heliostat review code

Run from the extracted root. Python 3.12 is used.
Install requirements-analysis.txt for CPU statistics, or requirements.txt plus
PyTorch 2.6.0 with CUDA 12.4 for training (driver compatibility required).

    python code/analyze_stats.py
    python code/readout.py
    python code/make_tables.py
    python code/make_claims.py

Create empty paper/ and figures/ directories before generating tables/figures.
The original dated protocol is PREREGISTRATION_LOG.md. Its historical flat-script
commands now require the code/ prefix. It is a supplied log, not independent
evidence of external preregistration timestamps. Main runs live in results/stage4/;
longer runs in stage18/, baseline runs in stage13/. Large model checkpoints are
not included. Full training is GPU-dependent and was not rerun during packaging.
TD-MPC2 is a separately installed upstream dependency at revision
332f19e4aba4bffe2dc736f45ea7f7bdc585903a; see baselines/tdmpc2_run.py.
'''
    payload = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in names}
    payload['README.md'] = readme.encode()
    payload['PREREGISTRATION_LOG.md'] = (ROOT / 'RESEARCH_NOTES.md').read_bytes()
    # Known project identities; this conservative scan is not a full anonymity audit.
    identities = ['nisarg', 'heli shah', 'nirma', 'info-gallary', '@users.noreply',
                  '23bce370', '23bce093', 'c:\\users\\dell']
    for name, data in payload.items():
        if Path(name).suffix in {'.py', '.md', '.json', '.txt'}:
            text = data.decode('utf-8-sig').lower()
            if any(term in text for term in identities):
                raise SystemExit(f'Identity review required before packaging: {name}')
    manifest = '\n'.join(f'{hashlib.sha256(data).hexdigest()}  {name}'
                         for name, data in sorted(payload.items())) + '\n'
    payload['MANIFEST.sha256'] = manifest.encode()
    target = ROOT / 'release/heliostat_review_code.zip'
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 14, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    print(f'Built {target.name}: {len(payload)} files, {target.stat().st_size:,} bytes. '
          'Known-identity scan passed; authors must inspect before submission.')


if __name__ == '__main__':
    main()
