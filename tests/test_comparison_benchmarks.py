"""Functional tests for the benchmark harness, without optional peers or speed thresholds."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from benchmarks import fixtures

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.version_info < (3, 11), reason="The benchmark runner uses tomllib")


def cli(*args, ok=True, **extra):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "benchmarks", *map(str, args)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert (result.returncode == 0) == ok, result.stderr + result.stdout
    return result.stdout if ok else result.stderr


def test_frozen_corpus_and_archived_measurements(tmp_path):
    fixtures.check()
    fixtures.export(tmp_path)
    assert len(fixtures.catalog()) == 140
    assert len(fixtures.replay()) == 304
    for key, case in fixtures.catalog().items():
        file = tmp_path / (key + ".json")
        assert fixtures.digest(file.read_bytes()) == case["sha256"]
        row = fixtures.load(file)
        assert len(row["tests"]) == len(row["surfaces"]) == 2
        assert all(len(q["uv"]) == len(q["xyz"]) == 65 for q in row["tests"])
    assert (tmp_path / fixtures.REPLAY.name).read_bytes() == fixtures.REPLAY.read_bytes()


def test_full_protocol_includes_diagnostics_without_timing_them():
    from benchmarks.ssx import schedule

    keys = list(fixtures.catalog())
    jobs = list(schedule(keys, ("mm", "sm", "oc"), matrix=True, rounds=None, repeats=7))
    slots = {(k, e, r) for k, e, r, _ in jobs}
    assert len(jobs) == len(slots) == 663
    times = {}
    for name, engine, _, n in jobs:
        times[name, engine] = times.get((name, engine), 0) + n
    reference = fixtures.read_csv(fixtures.BASELINE / "ssx.csv")
    assert times == {(r["case"], r["engine"]): int(r["n"] or 0) for r in reference}
    assert times["n19", "mm"] == 21
    assert times["n19", "smdef"] == times["n18offset_4", "mm"] == 0


def test_missing_geometry_and_between_vertex_error():
    from benchmarks.geometry import Surface, audit
    from benchmarks.residuals import sample_piece

    data = fixtures.surface_case("section")
    surfaces = list(map(Surface, data["surfaces"]))
    raw = {"curves": [], "isolated": [], "ok": False}
    empty = audit("section", "mm", surfaces, data, raw)
    assert not empty["done"] and empty["xyz"] is None

    # The endpoints of a diameter lie on the cylinder and the plane z=x/2.
    # The interior of the segment leaves the cylinder.
    xyz = [[1, 0, 0.5], [-1, 0, -0.5]]
    uv = [[0, 0.75, 5 / 6, 0.5], [0.5, 0.25, 1 / 6, 0.5]]
    chord = dict(type="transversal", closed=False, xyz=dict(kind="polyline", samples=xyz), stuv=uv)
    raw["curves"] = [chord]
    measured = audit("section", "mm", surfaces, data, raw)
    assert measured["vertex"]["worst"] < 1e-10
    assert measured["xyz"]["worst"] > 0.99
    assert measured["overruns"][0][2] > data["tol"]
    assert sample_piece(chord, surfaces)["peak"] > 0.99


def test_weighted_replay_preserves_geometry_and_contact_orientation():
    from benchmarks.csx_checks import compare_parameters, validate_transform

    record = fixtures.replay()[0]
    assert validate_transform([record]) < 1e-12

    def interval(t):
        return {"points": [], "ranges": [[[t, 0, 0], [0.0, 0.0, 0.0]]], "done": True}

    # For a = 2 a new parameter of 1/3 maps to 1/2.
    stats = compare_parameters(
        [record], {"same": {"answers": [interval(0.5)]}, "t": {"answers": [interval(1 / 3)]}}
    )
    assert stats["t"]["changes"] == []
    assert stats["t"]["max_position_shift"][0] < 1e-12


def test_run_and_compare_without_peer_dependencies(tmp_path):
    dest = tmp_path / "trial"
    cli(
        "ssx",
        "gnearby_circles",
        "n1611",
        "--repeats",
        "1",
        "--out",
        dest,
        MMCORE_OCC_PYTHON="unavailable",
        MMCORE_PEER_PYTHON="unavailable",
        SMLIB_PYEXT_LIB="unavailable",
    )
    record = fixtures.load(dest / "measurements.json")
    assert set(record["environment"]["versions"]) == {"mm"}
    loops = record["ssx"]["gnearby_circles"]["results"]["mm"]
    assert sorted(loops["topology"]["complete_turns"]) == [0, 1]
    assert loops["call"]["n"] == 1
    cad = record["ssx"]["n1611"]["results"]["mm"]
    assert np.max(cad["end_errors"]) < 1e-3
    assert 0 < cad["max_distance"] < 1e-3
    assert 0 < cad["paired_peak"] < 1e-3
    assert "gnearby_circles" in cli("compare", dest)
    assert "overwrite" in cli("ssx", "n3", "--out", dest, ok=False)
    assert "Unknown SSX" in cli("ssx", "bad-case", ok=False)
    assert "MMCORE_OCC_PYTHON" in cli(
        "ssx",
        "n3",
        "--engines",
        "oc",
        "--out",
        tmp_path / "missing",
        MMCORE_OCC_PYTHON=str(tmp_path / "missing-python"),
        ok=False,
    )


def test_mismatched_results_suppress_timing_ratio(tmp_path):
    row = fixtures.read_csv(fixtures.BASELINE / "ssx.csv")[0]
    (tmp_path / "measurements.json").write_text(json.dumps({}))

    def render():
        with (tmp_path / "ssx.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(row)
        return cli("compare", tmp_path)

    assert "1.000x" in render()
    row["nondegenerate"] = "0"
    assert "changed nondegenerate" in render() and "1.000x" not in render()
    row["input_sha256"] = "different"
    assert "different inputs" in render()


def test_reference_knots_and_contact_ranges():
    from benchmarks.csx_checks import intervals, overlap4

    data = fixtures.inputs()
    bound = overlap4(data["csx"]["overlap4_0.001"])
    assert len(bound["pieces"]) == 2 and bound["bound"] < 9e-9
    record = data["examples"]["overlap2"][0]
    # This span climbs away from the plane. An interval starting on the plane
    # cannot be accepted by checking just one of its ends.
    knots = np.unique(record["c"]["knot"])
    answer = {"ranges": [[[knots[-2]], [knots[-1]]]]}
    (item,) = intervals(record["c"], record["s"], answer, record["tol"])
    assert item["lower"] > 67 and item["upper"] == pytest.approx(67.43742325)


def test_evaluation_grid_and_scattered_pairs(tmp_path):
    dest = tmp_path / "evaluation"
    cli("eval", "--engines", "scipy", "--rounds", "1", "--repeats", "1", "--out", dest)
    rows = fixtures.read_csv(dest / "evaluation.csv")
    assert len(rows) == 8 and {r["mode"] for r in rows} == {"scattered", "grid"}
    assert all(int(r["points"]) == 1024 and float(r["peak_distance"]) < 1e-7 for r in rows)
    assert "n19-0 scipy" in cli("compare", dest)
