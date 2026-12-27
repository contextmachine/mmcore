"""Run guide examples independently with the selected installed Python interpreter."""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from catalog import PAGES_LIST, ROOT
from reference import API, signature
from render import source_text


def run(name, code, directory):
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=directory,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f'{name} failed\n{code}\n{result.stdout}')
    print(f'PASS {name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', action='store_true', help='also replay every model download')
    args = parser.parse_args()
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for page in PAGES_LIST:
            if page.slug in ('api', 'bestiary'):
                continue
            text = source_text(page)
            for i, block in enumerate(re.findall(r'```python\n(.+?)\n```', text, re.S), 1):
                run(f'{page.slug} #{i}', block, folder)
                count += 1
        check_imports = ['import inspect']
        for items in API.values():
            for module, name, implementation, _, _ in items:
                expected = signature(implementation, name)
                check_imports += [
                    f'from {module} import {name}',
                    f'params = inspect.signature({name}).parameters',
                    f'assert all(k in {expected!r} for k in params if not k.startswith("_")), {name!r}',
                ]
        run('API reference imports', '\n'.join(check_imports), folder)
        if args.cases:
            from examples_site import replay, collection
            for key in [*collection(), 'n14-fine']:
                name = key + '.json'
                (folder / name).write_bytes((ROOT / 'pages' / 'models' / name).read_bytes())
                code = replay(key)
                if key != 'line':
                    code += '\nassert len(result["branches"]) == len(data["branches"])'
                    code += '\nassert sorted((b.kind, b.closed) for b in result["branches"]) == sorted((b["kind"], b["closed"]) for b in data["branches"])'
                run(key, code, folder)
                count += 1
    print(count, 'examples passed')


if __name__ == '__main__':
    main()
