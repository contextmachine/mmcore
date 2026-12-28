# mmcore on GitHub Pages

Every push to `tiny` runs [the Pages workflow](../.github/workflows/pages.yml).
It builds the [documentation site](https://contextmachine.github.io/mmcore/)
from the pushed commit, checks the generated pages and deploys the
verified artifact. The package and container builds run independently.
If the documentation build or verification fails, the last successful
site stays online.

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

## Customize the site

Pandoc renders the Markdown chapters. The HTML templates live in
[`layout.py`](layout.py) for the shared layout, [`build.py`](build.py) for
the home page and [`examples_site.py`](examples_site.py) for the bestiary.
The [stylesheet](assets/style.css) sets type, spacing and the dark and light
palettes. The [viewer](assets/viewer.js) reads the same CSS colors for its
surface edges and intersection traces. The [wordmark](assets/wordmark.svg)
reproduces the ASCII lettering in the [build banner](../build.py).

## Update the documentation

Include documentation changes in the same commit or pull request as
the corresponding code. Review changes to Markdown headings because
they determine deep links and the README sections used by the builder.
`catalog.py` defines the navigation and redirects from the 2024 site.
`reference.py` selects the public imports and reads their signatures
from the checked-out Python source.

## Agent and offline editions

[`agent_docs.py`](agent_docs.py) renders Markdown from the expanded chapters
before Pandoc runs. It also reads the API entries, benchmark rows, skill and
recorded examples. Each HTML page links to Markdown and to `llms.txt`.
`llms-full.txt` combines the manual without duplicating per-symbol pages
or inlining the arrays. The JSON indexes `api.json` and `cases.json` identify
the release and source revision when available.

The wheel build packages the same content in `mmcore/_docs.zip`. Only the
standard library is needed to generate or search it. Source archives include
the inputs used to regenerate the bundle. Release workflows record the
commit in `pages/_revision.txt` before packaging so source installs can
link to the right revision without a Git checkout. Editable checkouts
read the live sources. To test a wheel without installing it, run
`python pages/check_wheel.py dist/*.whl` with a single wheel in `dist`.

The [skill](../.agents/skills/mmcore/SKILL.md) and [repository instructions](../AGENTS.md)
point to the installed manual. [Context7](../context7.json) reads the root
README and selected source guides. Keep unexpanded templates, historical
designs and internal review notes outside the index. See the
[agent guide](content/agents.md) for retrieval and replay examples.

## Refresh recorded examples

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

The first command replaces the snapshots in `pages/models/`. Review
geometry changes alongside `docs/nurbs-bestiary.svg` and commit the
updated snapshots with the relevant changes. The second command runs
each guide snippet in a separate process, verifies the API imports and
replays the downloadable cases, including the second tolerance of case 14.
The hosted build uses the committed snapshots and benchmark data.
It needs only Python, Node for JavaScript syntax checks, and Pandoc.

## Release checks

Check the [Pages run](https://github.com/contextmachine/mmcore/actions/workflows/pages.yml)
for the pushed commit. Verify the home page, the case index and an
example download at the published URL. Confirm that `starter-topic.html`
displays the current home page and that old article URLs reach the
corresponding guide.
