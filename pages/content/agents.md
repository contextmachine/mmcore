# Documentation for agents

Look up an operation in the Python environment that will run it, or start
with the [online documentation index](llms.txt). Both editions come from
the same guides, public Python signatures and recorded examples.

## Work offline

Since mmcore 0.64.0 the installed package includes a searchable manual.
Choose the interpreter used by the application. The following commands
read local files and do not execute the examples.

```sh
python -m mmcore.docs --version
python -m mmcore.docs search "surface intersection"
python -m mmcore.docs show nurbs_ssx
python -m mmcore.docs show surface-surface
python -m mmcore.docs example n14
```

Search returns names you can pass to `show`. Pass `--json` to `search`,
`show` or `example` for structured output. In an editable checkout, compare
the source version with the installed distribution metadata. If they
differ, [check the interpreter](installation.html#verify-the-interpreter)
before attributing a result to a release.

## Reproduce a case

[Case 14](case-n14.html) compares the same two surfaces at different
distance tolerances. The recorded result at `atol=0.001` is tangential.
At `atol=0.0001` the branch folds back and is transversal.

```sh
python -m mmcore.docs example n14 --python
python -m mmcore.docs example n14-fine --python
python -m mmcore.docs example n14-fine --data
```

The `--python` output is a standalone script with its own inputs.
Read it before running it. The `--data` output contains the saved JSON
including control points, knots, weights and result samples. Check each
new solve for completion before comparing it with the saved topology.

## Fetch a single reference

- [Index](llms.txt) lists the main tasks and guides. [Full manual](llms-full.txt) combines the chapters, API and case descriptions.
- [API index](api.json) lists imports and signatures. Request [nurbs_ssx](api/nurbs_ssx.md) for a single operation.
- [Case index](cases.json) lists solvers, tolerances, expected topology and links to the recorded inputs and results.
- [Surface intersection](surface-surface.md) retains the equations, Python and result tables. Use the Markdown link on any page to get its plain-text edition.

## Find mmcore in Context7

In a [Context7](https://context7.com/) client, resolve `mmcore` and check
that the repository is `contextmachine/mmcore`. Include the input types,
the operation and the expected output in the question. For example,
“How do I intersect two NURBS surfaces in Python and recover paired
UV coordinates on both surfaces?” If the index is missing or describes
another release, use the local manual.

## Use the mmcore skill

The [mmcore skill](skills/mmcore/SKILL.md) helps a coding agent choose a
solver, preserve parameter correspondence and check the geometry. A project
that supports the Agent Skills format can use the
[skill directory on GitHub](https://github.com/contextmachine/mmcore/tree/tiny/.agents/skills/mmcore).
With the skills CLI, select just this skill.

```sh
npx skills add contextmachine/mmcore --skill mmcore
```

If your agent reads project instructions such as `AGENTS.md`, a short
entry in the consuming project can point it to the installed manual.

```text
For mmcore CAD tasks, use the project's Python interpreter. Search with
python -m mmcore.docs search "surface intersection" (substitute the task).
Use python -m mmcore.docs show NAME for the matching symbol or guide.
Check the version and the solver's completion status.
```
