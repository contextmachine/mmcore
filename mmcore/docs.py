"""Read the installed mmcore manual without the network or native extensions."""
import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from zipfile import ZipFile

from mmcore import __version__

GUIDE_ALIASES = {'ccx': 'curve-curve', 'csx': 'curve-surface', 'ssx': 'surface-surface'}


def manual():
    package = Path(__file__).resolve().parent
    # In a checkout, use live sources even if a previous wheel build or editable
    # install left old metadata behind. Keep build helpers off the import path.
    root = package.parent
    generator = root / 'pages' / 'agent_docs.py'
    if (root / 'pyproject.toml').is_file() and generator.is_file():
        source = subprocess.check_output([sys.executable, '-IB', str(generator), '-'])
        return ZipFile(io.BytesIO(source)), 'checkout'
    return ZipFile(package / '_docs.zip'), 'package'


def normalize(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return ' '.join(re.findall('[a-z0-9]+', text))


def terms(text):
    variants = {'intersect': 'intersection', 'intersecting': 'intersection',
                'intersections': 'intersection', 'curves': 'curve', 'surfaces': 'surface',
                'points': 'point', 'loops': 'loop', 'overlaps': 'overlap',
                'reversed': 'reverse', 'cones': 'cone', 'knots': 'knot',
                'tangencies': 'tangent', 'tangency': 'tangent', 'tangential': 'tangent'}
    return {variants.get(word, word) for word in normalize(text).split()
            if word not in {'a', 'an', 'the', 'of', 'on', 'in', 'for', 'with', 'to', 'and'}}


def records(guides, symbols, cases):
    for key, g in guides.items():
        yield 'guide', key, g['title'], g['description'], key + '.md'
    for name, s in symbols.items():
        yield 'api', name, name, s['description'], f'api/{name}.md'
    for key, c in cases.items():
        yield 'case', key, c['name'], c['description'], f'cases/{key}.md'


def search(book, entries, symbols, query, limit):
    wanted = terms(query)
    if not wanted:
        return []
    phrase = normalize(query)
    if re.fullmatch(r'case \d+', phrase):
        phrase = 'n' + phrase.split()[1]
        wanted = {phrase}
    matches = []
    for kind, key, title, description, path in entries:
        name, summary = terms(key + ' ' + title), terms(description)
        identifiers = [key, title]
        if kind == 'api':
            identifiers.append(symbols[key]['module'] + '.' + key)
            summary.update(terms(symbols[key]['group']))
        exact = phrase in map(normalize, identifiers)
        primary = wanted <= name | summary
        if not exact and not primary:
            # Search the actual chapter, excluding target URLs common to many pages.
            body = re.sub(r'https?://\S+', '', book.read(path).decode('utf-8'))
            if not wanted <= name | summary | terms(body):
                continue
        score = 10 * len(wanted & name) + 3 * len(wanted & summary)
        if primary:
            score += 12
        if exact or GUIDE_ALIASES.get(phrase) == key:
            score += 100
        if wanted == name:
            score += 10
        if not primary and key in ('index', 'api', 'bestiary', 'agents', 'migration'):
            score -= 8
        matches.append((score, dict(kind=kind, key=key, title=title, description=description)))
    matches.sort(key=lambda hit: -hit[0])
    return [record for _, record in matches[:limit]]


def arguments(argv):
    parser = argparse.ArgumentParser(
        prog='python -m mmcore.docs', description=__doc__,
        epilog='Try: search "surface intersection", show nurbs_ssx, example n14-fine')
    parser.add_argument('--version', action='store_true', help='compare the documentation and distribution versions')
    parser.add_argument('--json', action='store_true', help='return a machine-readable response')
    commands = parser.add_subparsers(dest='command')
    find = commands.add_parser('search', help='find guides, Python symbols and cases')
    find.add_argument('words', nargs='+')
    find.add_argument('--limit', type=int, default=8, help='maximum number of results (default 8)')
    show = commands.add_parser('show', help='print a guide, a Python symbol, a case or the skill')
    show.add_argument('name', nargs='?', default='index')
    example = commands.add_parser('example', help='list examples or inspect a recorded solve without running it')
    example.add_argument('key', nargs='?')
    mode = example.add_mutually_exclusive_group()
    mode.add_argument('--python', action='store_true', help='print a self-contained Python replay')
    mode.add_argument('--data', action='store_true', help='print the original JSON fixture with result samples')
    for cmd in (find, show, example):
        cmd.add_argument('--json', action='store_true', default=argparse.SUPPRESS, help='emit structured JSON')
    args = parser.parse_args(argv)
    if args.command == 'search' and args.limit < 1:
        parser.error('--limit must be positive')
    if args.command == 'example' and (args.data or args.python):
        if not args.key:
            parser.error('specify an example key for --python or --data')
        if args.json:
            parser.error('choose one of --json, --python and --data')
    if not args.command and not args.version:
        parser.print_help()
        parser.exit()
    return args


def run(args, book, origin):
    index = json.loads(book.read('guides.json'))
    guides = index.pop('guides')
    meta = dict(index, distribution_version=__version__, origin=origin)

    def report(**fields):
        print(json.dumps(dict(meta, **fields), ensure_ascii=False, indent=2))

    if args.version:
        if args.json:
            report()
        else:
            print(f"mmcore docs {index['version']} ({origin}, {index['revision'] or 'revision unknown'})")
            print(f'Distribution {__version__}')
            if __version__ != index['version']:
                print('Versions differ. Check the interpreter, editable metadata and native extensions.')
        return 0
    cases = json.loads(book.read('cases.json'))['cases']
    symbols = json.loads(book.read('api.json'))['symbols']
    entries = list(records(guides, symbols, cases))
    if args.command == 'search' or (args.command == 'example' and not args.key):
        if args.command == 'search':
            found = search(book, entries, symbols, ' '.join(args.words), args.limit)
        else:
            found = [dict(kind='case', key=k, title=v['name'], description=v['description'])
                     for k, v in cases.items()]
        if args.json:
            report(results=found)
        elif not found:
            print('No matches. Try a symbol, a geometry type or a case name.')
        else:
            for r in found:
                title = '' if r['title'] == r['key'] else ' · ' + r['title']
                print(f"{r['kind']:5} {r['key']}{title}\n      {r['description']}")
        return 0

    if args.command == 'example':
        name = args.key
        entries = [e for e in entries if e[0] == 'case']
    else:
        entries.append(('skill', 'skill', 'mmcore', '', 'skills/mmcore/SKILL.md'))
        entries.append(('index', 'llms.txt', 'Documentation index', '', 'llms.txt'))
        name = args.name.removesuffix('.md').removesuffix('.html')
        name = name.removeprefix('cases/').removeprefix('case-').removeprefix('api/')
        name = GUIDE_ALIASES.get(name.casefold(), name)
        if name.startswith('mmcore.'):
            for key, item in symbols.items():
                if name == item['module'] + '.' + key:
                    name = key
                    break
    for kind, key, _, _, path in entries:
        if name.casefold() != key.casefold():
            continue
        if args.command == 'example':
            if args.data:
                path = f'assets/models/{key}.json'
            if args.python:
                path = f'examples/{key}.py'
        if args.json:
            if kind == 'api':
                report(kind=kind, key=key, **symbols[key])
            elif kind == 'case':
                report(kind=kind, **cases[key])
            else:
                report(kind=kind, key=key, markdown=book.read(path).decode('utf-8'))
        else:
            sys.stdout.write(book.read(path).decode('utf-8'))
        return 0
    message = f'Unknown documentation key {name!r}. Use search or example to list matches.'
    if args.json:
        report(error=message)
    else:
        print(message, file=sys.stderr)
    return 1


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    args = arguments(argv)
    book, origin = manual()
    with book:
        return run(args, book, origin)


if __name__ == '__main__':
    sys.exit(main())
