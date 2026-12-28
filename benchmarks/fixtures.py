"""Frozen Cartesian controls, knot domains, weights and independent input probes.

Keep the worker side usable with just the standard library and NumPy. In
particular, the pythonocc interpreter need not have SciPy or mmcore installed.
"""

import csv
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
DATA = SUITE / "data"
BASELINE = SUITE / "baseline" / "0.64.0"
REPLAY = ROOT / "examples/csx/bez_csx_replay.jsonl"


def load(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(record):
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode()


@lru_cache(maxsize=1)
def inputs():
    return load(DATA / "inputs.json.gz")


@lru_cache(maxsize=1)
def plan():
    return load(DATA / "plan.json")


@lru_cache(maxsize=1)
def catalog():
    """Input hashes are for the expanded record, including the 65 probe locations."""
    frozen = inputs()
    result = {r["name"]: r for r in frozen["main"]}
    for name, control in frozen["controls"].items():
        result[name] = dict(name=name, tol=control["tolerance"], **control)
    return result


def surface_case(key):
    frozen = inputs()
    data = frozen["ssx"][key].copy()
    pair = [frozen["surfaces"][i] for i in data["surfaces"]]
    data["surfaces"] = [s for s, _ in pair]
    data["tests"] = [q for _, q in pair]
    if digest(encode(data)) != catalog()[key]["sha256"]:
        raise ValueError(f"{key}: the expanded SSX input differs from its manifest")
    return data


def replay():
    return [json.loads(row) for row in REPLAY.read_bytes().splitlines()]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    """No optional engines, native builds, local archives or network required."""
    ref = load(BASELINE / "measurements.json.gz")
    if load(BASELINE / "environment.json") != ref["meta"]["environment"]:
        raise ValueError("Reference environment changed")
    frozen = inputs()
    if set(catalog()) != set(frozen["ssx"]) or set(catalog()) != set(ref["ssx"]):
        raise ValueError("SSX inventory changed")
    pairs = set()
    for name, case in ref["ssx"].items():
        surface_case(name)
        if catalog()[name]["sha256"] != case["info"]["sha256"]:
            raise ValueError(f"{name}: mismatched input digest")
        pairs.update((name, e) for e in case["results"])
    ssx = read_csv(BASELINE / "ssx.csv")
    if len(pairs) != len(ssx) or pairs != {(row["case"], row["engine"]) for row in ssx}:
        raise ValueError("SSX baseline and evidence differ")
    for row in ssx:
        key, engine = row["case"], row["engine"]
        rec = ref["ssx"][key]["results"][engine]
        if (
            row["input_sha256"] != catalog()[key]["sha256"]
            or int(row["nondegenerate"]) != rec["n_curves"]
            or row["ok"] != str(rec["ok"])
            or row["call_ms"] != str(rec.get("call", {}).get("median", ""))
        ):
            raise ValueError(f"Bad baseline row for {key} {engine}")
    if digest(REPLAY.read_bytes()) != ref["csx"]["source_sha256"]:
        raise ValueError("The Bézier replay differs from the baseline")
    if digest(encode(frozen["examples"]) + b"\n") != ref["csx"]["examples_sha256"]:
        raise ValueError("NURBS example geometry changed")
    for group in ("timingA", "timingB", "timingCtrl"):
        if not set(plan()[group]) <= set(catalog()):
            raise ValueError("Unknown input in timing plan")
    if set(plan()["timingA"]) != {v["name"] for v in frozen["main"]}:
        raise ValueError("The primary timing cases do not match the main inputs")
    for group in ("refine", "native"):
        if any(tuple(pair.split(":")) not in pairs for pair in plan()[group]):
            raise ValueError(f"{group} has an unknown solver/case pair")
    evals = {(q["case"], q["engine"], q["mode"]): q for q in ref["evaluation"]}
    evaluation = read_csv(BASELINE / "evaluation.csv")
    if len(evaluation) != len(evals):
        raise ValueError("Missing surface evaluations")
    for row in evaluation:
        r = evals.pop((row["surface"], row["engine"], row["mode"]))
        if float(row["ms"]) != r["times"]["median"] or float(row["peak_distance"]) != r["max_error"]:
            raise ValueError("An evaluation differs from the reference")
    batches = {}
    for group, trials in ref["csx"]["nurbs_examples"].items():
        for engine, v in trials.items():
            batches[group, engine] = (v["median"], v["points"], v["intervals"])
    for engine, v in ref["csx"]["batch"].items():
        batches["bezier-replay", engine] = (v["times"]["prepared"]["median"], v["points"], v["ranges"])
    for engine, v in ref["csx"]["weighted"]["summary"].items():
        batches["reparameterized-replay", engine] = (v["prepared"]["median"], v["points"], v["ranges"])
    for row in read_csv(BASELINE / "csx.csv"):
        if (float(row["prepared_ms"]), int(row["points"]), int(row["intervals"])) != batches.pop(
            (row["workload"], row["interface"])
        ):
            raise ValueError("CSX results differ from the reference")
    if batches:
        raise ValueError("Missing CSX reference rows")
    print(
        f"{len(catalog())} SSX configurations, {len(pairs)} solver results, {len(replay())} replay queries, "
        f"{sum(map(len,frozen['examples'].values()))} NURBS queries and {len(ref['evaluation'])} evaluation results verified."
    )


def export(out):
    """Expand the shared control nets for use by a different kernel."""
    check()
    frozen = inputs()
    for name in catalog():
        (out / (name + ".json")).write_bytes(encode(surface_case(name)))
    for field, name in [
        ("main", "manifest"),
        ("controls", "controls"),
        ("csx", "csx"),
        ("examples", "csx-examples"),
    ]:
        (out / (name + ".json")).write_bytes(encode(frozen[field]) + b"\n")
    (out / REPLAY.name).write_bytes(REPLAY.read_bytes())
    (out / "plan.json").write_bytes((DATA / "plan.json").read_bytes())
    print(f"Expanded inputs: {out}")
