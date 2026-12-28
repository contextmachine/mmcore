"""Smoke-test the offline manual inside a built wheel, without installing mmcore."""
from email.parser import BytesParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from catalog import CASE_NOTES, REVISION, VERSION


def main(wheel):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        with ZipFile(wheel) as archive:
            # Extract only the CLI and its metadata. No other modules or network
            # access are needed to search or retrieve a runnable example.
            metadata = f'mmcore-{VERSION}.dist-info/METADATA'
            for name in ('mmcore/__init__.py', 'mmcore/docs.py', 'mmcore/_docs.zip', metadata):
                archive.extract(name, root)
            info = BytesParser().parsebytes(archive.read(metadata))
            assert info['Version'] == VERSION
            assert not any(n.startswith(('docs/', 'pages/')) for n in archive.namelist())
        with ZipFile(root / 'mmcore/_docs.zip') as manual:
            assert manual.testzip() is None
            for key in [*CASE_NOTES, 'n14-fine']:
                program = manual.read(f'examples/{key}.py')
                compile(program, key, 'exec')
                assert json.loads(manual.read(f'assets/models/{key}.json'))['complete']
            assert 'mmcore' in manual.read('skills/mmcore/SKILL.md').decode()

        def run(*args, expected=0):
            code = ("import sys,runpy;sys.path.insert(0,'.');"
                    "runpy.run_module('mmcore.docs',run_name='__main__')")
            result = subprocess.run([sys.executable, '-IBS', '-c', code, *args], cwd=root,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
            assert result.returncode == expected, (args, result.stderr)
            return result.stdout

        meta = json.loads(run('--version', '--json'))
        assert meta['origin'] == 'package'
        assert meta['version'] == meta['distribution_version'] == VERSION
        if REVISION:
            assert meta['revision'] == REVISION
        assert 'surface-surface' in run('search', 'surface intersection')
        assert 'nurbs_ssx' in run('search', 'nurbs_ssx', '--limit', '1')
        entry = json.loads(run('show', 'nurbs_ssx', '--json'))
        assert entry['statement'] == 'from mmcore.numeric.intersection.ssx import nurbs_ssx'
        assert 'atol=' in entry['signature']
        assert '```python' in run('show', 'curve-curve')
        assert run('show', 'case-section.md') == run('example', 'section')
        assert run('show', 'api/nurbs_ssx.md') == run('show', 'nurbs_ssx')
        assert json.loads(run('example', 'n14', '--json'))['expected']['branches'][0]['kind'] == 'tangential'
        fine = json.loads(run('example', 'n14-fine', '--data'))
        assert fine['atol'] == 0.0001 and fine['branches'][0]['kind'] == 'transversal'
        assert len(json.loads(run('example', 'line', '--data'))['hits']) == 2
        compile(run('example', 'n14', '--python'), 'n14', 'exec')
        assert 'error' in json.loads(run('show', '../pyproject.toml', '--json', expected=1))
        print(f'{wheel.name}: offline CLI, version, API, skill and all recorded inputs verified.')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
