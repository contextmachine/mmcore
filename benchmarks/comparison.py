"""Match measurements by input and interface. Never award a speedup for missing geometry."""

from .fixtures import read_csv, load

# Key, comparability fields, solver outcome, timer and sampled error columns.
TABLES = {
    "ssx": (
        ("case", "engine"),
        ("input_sha256", "requested", "audit_distance"),
        (
            "ok",
            "status",
            "curve_records",
            "nondegenerate",
            "native_closed",
            "point_like_sm",
            "isolated",
            "singularities",
            "regions",
        ),
        "call_ms",
        ("max_distance", "paired_peak"),
    ),
    "csx": (
        ("workload", "interface"),
        ("requested", "calls"),
        ("finished", "points", "intervals"),
        "prepared_ms",
        ("max_sampled_distance_on_intervals",),
    ),
    "evaluation": (("surface", "engine", "mode"), ("points",), (), "ms", ("peak_distance",)),
}


def index(path, keys):
    result = {}
    for row in read_csv(path):
        k = tuple(row[field] for field in keys)
        if k in result:
            raise ValueError(f"{path}: duplicate {k}")
        result[k] = row
    return result


def changes(a, b, fields):
    return [f"{k} {a[k] or '-'} -> {b[k] or '-'}" for k in fields if a[k] != b[k]]


def measurements(folder):
    for name in ("measurements.json", "measurements.json.gz"):
        if (folder / name).is_file():
            return load(folder / name)
    raise ValueError(f"No measurements in {folder}")


def comparable(name, row, latest, baseline):
    if name == "csx":
        field = "source_sha256" if row["workload"].endswith("replay") else "examples_sha256"
        return latest["csx"][field] == baseline["csx"][field]
    if name == "evaluation":
        return latest["evaluation_inputs"][row["surface"]] == baseline["evaluation_inputs"][row["surface"]]
    return True


def valid_output(row):
    return row.get("ok", "True") == "True" and row.get("calls") == row.get("finished")


def number(x):
    return f"{float(x):.6g}" if x else "-"


def compare(run, against):
    seen = 0
    latest, previous = measurements(run), measurements(against)
    for result in (latest, previous):
        if "evaluation" in result and "evaluation_inputs" not in result:
            if "ssx" not in result:
                raise ValueError("Missing hashes for evaluation inputs")
            result["evaluation_inputs"] = {
                t["case"]: result["ssx"][t["case"].split("-")[0]]["info"]["sha256"]
                for t in result["evaluation"]
            }
    for name, (keys, inputs, outcome, metric, errors) in TABLES.items():
        path = run / (name + ".csv")
        if not path.is_file():
            continue
        current = index(path, keys)
        prior = index(against / path.name, keys)
        print(f"{name} · {metric}, previous -> current · relative time · observed errors")
        for key, row in current.items():
            label = " ".join(key)
            seen += 1
            if key not in prior:
                print(label, "no reference")
                continue
            old = prior[key]
            if changes(old, row, inputs) or not comparable(name, row, latest, previous):
                print(label, "different inputs, skipping")
                continue
            changed = changes(old, row, outcome)
            new_ms, old_ms = row[metric], old[metric]
            timing = f"{old_ms or '-'} -> {new_ms or '-'}"
            if old_ms and new_ms and float(old_ms) > 0 and not changed and valid_output(row):
                timing = f"{float(old_ms):9.3f} -> {float(new_ms):9.3f}  {float(new_ms)/float(old_ms):.3f}x"
            if changed:
                timing += "  changed " + ", ".join(changed)
            values = "  ".join(f"{e} {number(old[e])} -> {number(row[e])}" for e in errors)
            print(f"{label:<39s}  {timing}  {values}")
    if not seen:
        raise ValueError(f"No benchmark CSV rows found under {run}")
