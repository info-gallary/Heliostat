"""CPU-only integrity checks; does not import training code or modify evidence."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def verify():
    errors = []
    sources = [*ROOT.glob('code/*.py'), *ROOT.glob('baselines/*.py'), *ROOT.glob('scripts/*.py')]
    for path in sources:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    manifest = ROOT / 'results/MANIFEST.sha256'
    entries = manifest.read_text().splitlines()
    for line in entries:
        digest, name = line.split('  ', 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f'Missing or changed evidence: {name}')
        elif path.suffix == '.json':
            json.loads(path.read_text())
    # The paper is kept outside the public repository; check its inputs only where it exists.
    main_tex = ROOT / 'paper/main.tex'
    paper_note = 'paper inputs not checked (paper/ is not in this checkout)'
    if main_tex.is_file():
        paper_note = 'paper inputs present'
        tex = main_tex.read_text(encoding='utf-8')
        for name in re.findall(r'\\input\{([^}]+)\}', tex):
            if not (ROOT / 'paper' / name).is_file():
                errors.append(f'Missing LaTeX input: {name}')
        for name in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex):
            if not (ROOT / 'figures' / name).is_file():
                errors.append(f'Missing paper figure: {name}')
        for section in ['Impact Statement', 'AI Disclosure Statement']:
            if '\\section*{' + section + '}' not in tex:
                errors.append(f'Missing {section}')
    for env in ['Hopper-v5', 'HalfCheetah-v5', 'Ant-v5']:
        for method in ['single', 'l3_agree', 'twin_agree', 'pets_min', 'pets_l3_agree']:
            for seed in range(10, 20):
                path = ROOT / f'results/stage4/{env}_{method}_seed{seed}.json'
                if not path.is_file():
                    errors.append(f'Missing confirmatory run: {path.name}')
                else:
                    run = json.loads(path.read_text())
                    if (run['env'], run['method'], run['seed']) != (env, method, seed):
                        errors.append(f'Run identity mismatch: {path.name}')
    for env in ['Hopper-v5', 'HalfCheetah-v5']:
        for method in ['single', 'l3_agree', 'pets_min', 'pets_l3_agree']:
            for seed in range(10, 15):
                if not (ROOT / f'results/stage18/{env}_{method}_seed{seed}.json').is_file():
                    errors.append(f'Missing stage18 run: {env}/{method}/{seed}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS: {len(sources)} Python files parsed; {len(entries)} evidence hashes and JSON checked; '
          f'190 expected runs present; {paper_note}.')


if __name__ == '__main__':
    verify()
