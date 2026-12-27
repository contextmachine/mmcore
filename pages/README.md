# mmcore on GitHub Pages

The [documentation site](https://contextmachine.github.io/mmcore/) is
published from `codex/github-pages`. This branch carries the documentation
builder on top of a release of `tiny`. A push to this branch runs
[the Pages workflow](../.github/workflows/pages.yml). The package release
and container workflows use other branches.

## Build a preview

The static build uses Python 3.11 or later and Pandoc 3.8.3. It reads
the version from `pyproject.toml`, the getting-started examples from
`README.md`, the active guides and drawings in `docs/` and the supplemental
chapters in `pages/content/`. Source links point back to the matching
project files. The generated website is confined to `build/pages/`.

Run each command at the repository root.

```sh
python3 pages/build.py
python3 pages/verify.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory build/pages
```

Open [the local preview](http://127.0.0.1:8000/). Use an HTTP server so
the case viewer and search can load their local JSON files. Regular
articles, navigation and SVG illustrations also work without JavaScript.

## Refresh for a release

Bring the desired `tiny` revision into this branch, keeping the Pages
workflow here. Review changes in the Markdown headings because they
determine deep links and the README sections used by the builder.
`catalog.py` defines the navigation and redirects from the 2024 site.
`reference.py` selects the public imports and reads their signatures
from the checked-out Python source.

The model files are recorded results. The browser evaluates the surface
grids for display and draws the stored branch vertices. To refresh them,
use a Python environment with the matching compiled mmcore release,
NumPy, SciPy and Rich. The gallery inputs come from the tracked examples
and tests. Run without other script arguments.

```sh
python -I pages/sample_cases.py
python pages/check_examples.py --cases
python3 pages/build.py
python3 pages/verify.py
```

The first command replaces the snapshots in `pages/models/`. Inspect
geometry changes alongside `docs/nurbs-bestiary.svg`. The second runs
each guide snippet in a separate process, verifies the API imports and
replays the downloadable cases, including the second tolerance of case 14.
The hosted build uses committed snapshots, so it only needs Python, Node
for JavaScript syntax checks, and Pandoc. It publishes only the verified
static output.

## Release checks

Check the home page, the case index and an example download at the
published URL. Confirm that `starter-topic.html` displays the new home
page and that old article URLs reach the corresponding guide. To revert
a site change, revert its commit on the documentation branch and publish
that branch again.
