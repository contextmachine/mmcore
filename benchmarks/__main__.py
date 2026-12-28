"""Run from the root of a built mmcore checkout."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from . import fixtures


def positive(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    cli = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    commands = cli.add_subparsers(dest="task", required=True)
    commands.add_parser("check", help="verify the frozen inputs and reference run without optional solvers")
    commands.add_parser("list", help="list SSX configuration names and tolerances")
    export = commands.add_parser("export", help="expand the inputs to standalone JSON for another solver")
    export.add_argument("--out", type=Path, required=True)
    diff = commands.add_parser("compare", help="compare an output directory with a saved run")
    diff.add_argument("run", type=Path)
    diff.add_argument("--against", type=Path, default=fixtures.BASELINE)
    for task, desc in [
        ("ssx", "surface intersections (four examples by default)"),
        ("csx", "NURBS examples, contacts and the two 304-query Bézier workloads"),
        ("eval", "scattered pairs and grids on four surfaces"),
        ("full", "the complete protocol for the chosen engines, including slow controls"),
    ]:
        p = commands.add_parser(task, help=desc)
        p.add_argument(
            "--engines",
            default="mm",
            help=(
                "comma-separated mm,sm,oc or all (default mm)"
                if task in ("ssx", "csx")
                else "comma-separated mm,sm,oc,scipy,geomdl,splipy,rhino3dm or all (default mm)"
            ),
        )
        p.add_argument("--out", type=Path, help="new or empty directory (default build/benchmarks/<unique>)")
        p.add_argument(
            "--repeats",
            type=positive,
            help=(
                "timed batches per round (default 13)"
                if task == "eval"
                else "timed calls per round (default 7, or 13 for evaluation)"
            ),
        )
        p.add_argument("--rounds", type=positive, help="override the recorded round counts")
        p.add_argument(
            "--timeout",
            type=positive,
            default=240,
            help="seconds per worker, including startup (default 240)",
        )
        if task == "ssx":
            p.add_argument("cases", nargs="*", help="e.g. n19 n3 n1611")
            p.add_argument("--matrix", action="store_true", help="all SSX cases and diagnostic controls")
            p.add_argument(
                "--once", action="store_true", help="one untimed solve per input, including slow cases"
            )
        if task == "full":
            p.add_argument(
                "--native-smlib", action="store_true", help="also compile and run the standalone C++ audit"
            )
    return cli


def choose(args, available):
    eligible = available if args.task in ("full", "eval") else available[:3]
    requested = tuple(args.engines.split(",")) if args.engines != "all" else eligible
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(eligible):
        raise ValueError(f"Choose distinct engines for {args.task} from {', '.join(eligible)}")
    if args.task == "full" and not set(requested).intersection(available[:3]):
        raise ValueError("Full runs need an intersection engine. Use eval for evaluation only.")
    if getattr(args, "native_smlib", False):
        if "sm" not in requested or not (
            os.environ.get("USD_BREP_ROOT") and os.environ.get("SMLIB_PYEXT_LIB")
        ):
            raise ValueError("--native-smlib needs sm, USD_BREP_ROOT and SMLIB_PYEXT_LIB")
    return requested


def destination(target):
    if target:
        path = target.expanduser().absolute()
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(f"Will not overwrite existing results in {path}")
        path.mkdir(parents=True, exist_ok=True)
        return path
    home = fixtures.ROOT / "build" / "benchmarks"
    home.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=home))


def execute(args):
    if not __debug__:
        raise ValueError("Use a Python interpreter with assertions enabled")
    if args.task == "check":
        fixtures.check()
        return 0
    if args.task == "export":
        fixtures.export(destination(args.out))
        return 0
    if args.task == "list":
        for name, c in fixtures.catalog().items():
            print(f"{name:<28s} {c['tol']:g}  {c.get('source','main')}")
        return 0
    if args.task == "compare":
        from .comparison import compare

        compare(args.run, args.against)
        return 0
    from .runtime import ENGINES, Run
    from .records import write

    engines = choose(args, ENGINES)
    intersection = tuple(x for x in engines if x in ("mm", "sm", "oc"))
    keys = getattr(args, "cases", None)
    matrix = args.task == "full" or getattr(args, "matrix", False)
    if getattr(args, "once", False) and (args.rounds or args.repeats):
        raise ValueError("--once is incompatible with --rounds and --repeats")
    if matrix and keys:
        raise ValueError("Choose either --matrix or individual cases")
    if keys:
        invalid = set(keys) - fixtures.catalog().keys()
        if invalid:
            raise ValueError(f"Unknown SSX case(s): {', '.join(sorted(invalid))}. Use list to inspect names.")
        if len(set(keys)) != len(keys):
            raise ValueError("Use --repeats for repeated cases")
    if matrix:
        keys = fixtures.plan()["timingA"] + list(fixtures.inputs()["controls"])
    run = Run(destination(args.out), engines, args.timeout)
    print(f"Results: {run.out}", flush=True)
    config = {k: v for k, v in vars(args).items() if k != "out"}
    env = run.preflight(config)
    result = {"environment": env}
    if args.task in ("ssx", "full"):
        from . import ssx

        result["ssx"] = ssx.measure(
            run,
            keys or ssx.DEFAULT_CASES,
            intersection,
            rounds=1 if getattr(args, "once", False) else args.rounds,
            repeats=0 if getattr(args, "once", False) else (args.repeats or 7),
            matrix=matrix,
        )
        write(run.out / "measurements.json", result)
    if args.task in ("csx", "full"):
        from . import csx_checks

        result["csx"] = csx_checks.run_suite(run, intersection, args.rounds or 3, args.repeats or 7)
        write(run.out / "measurements.json", result)
    if args.task in ("eval", "full"):
        from . import evaluation

        result["evaluation_inputs"] = {
            key: fixtures.catalog()[key.split("-")[0]]["sha256"] for key in evaluation.KEYS
        }
        result["evaluation"] = evaluation.run_suite(run, engines, args.rounds or 3, args.repeats or 13)
        write(run.out / "measurements.json", result)
    if args.task == "full" and not run.failed:
        from . import extras

        result["checks"] = extras.run_suite(run, result, standalone=args.native_smlib)
        write(run.out / "measurements.json", result)
    if run.failed:
        print(f"{len(run.failed)} worker or audit failures. See {run.out/'failures.json'}.", file=sys.stderr)
        return 1
    print(f"Saved {run.out/'measurements.json'}")
    return 0


def main():
    args = parser().parse_args()
    # Limit threaded BLAS in the parent before importing NumPy or SciPy.
    if args.task not in ("check", "list", "compare", "export"):
        from . import THREAD_LIMITS

        for name in THREAD_LIMITS:
            os.environ[name] = "1"
    try:
        return execute(args)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
