"""Exercise generation, replay, ordered admission, and canonical files."""

import hashlib
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

scratch, generator, clang, loom_cc = sys.argv[1:]
root = Path(scratch)
if root.exists():
    shutil.rmtree(root)
root.mkdir()


def leaf(archetype, parameters, element="I32", operations="ModularArithmetic"):
    return dict(
        archetype=archetype, parameters=parameters, element=element, operations=operations
    )


def request(tree, target_size, seed=432):
    return dict(tree=tree, target_size=target_size, seed=seed)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def generate(name, rows, workers=1, compiler=clang, driver=loom_cc):
    document = root / f"{name}.json"
    document.write_text(json.dumps(rows))
    output = root / name
    result = subprocess.run(
        [generator, "generate", str(document), str(output), compiler, driver, str(workers)],
        capture_output=True, text=True,
    )
    return result, output


def successful(name, rows, workers=1, driver=loom_cc):
    result, output = generate(name, rows, workers, driver=driver)
    assert result.returncode == 0, result.stderr
    data = (output / "manifest.json").read_bytes()
    manifest = json.loads(data)
    assert data == json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    assert digest(data) == result.stdout.strip()
    files = {"manifest.json": data}
    for row in manifest["workloads"]:
        assert row["lineage"]["tree"] == row["identity"]["tree"]
        for attempt in row["outcome"]["attempts"]:
            for file in attempt["files"].values():
                contents = (output / file["path"]).read_bytes()
                assert digest(contents) == file["sha256"]
                files[file["path"]] = contents
    return manifest["workloads"], files


catalog = [
    ("Accumulate", 157, {"lanes": 3, "trip_count": 16}),
    ("BitSerial", 260, {"bits": 32, "lanes": 2}),
    ("Broadcast", 145, {"fan_out": 8}),
    ("Butterfly", 294, {"points": 8}),
    ("Compaction", 225, {"keep_rate": 777, "lanes": 2}),
    ("DataDependentLoop", 171, {"form": "VariableBound", "lanes": 2}),
    ("Gather", 244, {"pattern": "Csr", "lanes": 2}),
    ("IrregularFanIn", 376, {"fan_ins": [12, 1, 3]}),
    ("LoopCarried", 152, {"distance": 3, "body_depth": 4}),
    ("MemoryCarried", 124, {"distance": 3, "direction": "Backward", "lanes": 2}),
    ("Predicated", 179, {"branches": 3, "form": "IfElse"}),
    ("RandomDag", 153, {"nodes": 8, "edge_density": 625}),
    ("Reconvergent", 130, {"short_depth": 2, "long_depth": 6}),
    ("ReductionTree", 106, {"kind": "Sum", "lanes": 8}),
    ("ScatterUpdate", 179, {"bins": 8, "conflict_rate": 500, "lanes": 2}),
    ("SerialChain", 91, {"depth": 4}),
    ("SimdBand", 121, {"lanes": 4}),
    ("SortNetwork", 175, {"width": 8, "network": "OddEven"}),
    ("StencilWindow", 132, {"dimensions": 2, "radius": 1, "boundary": "None"}),
    ("Strided", 149, {"stride": 7, "lanes": 2}),
    ("Systolic", 239, {"rows": 3, "columns": 3}),
    ("TableLookup", 171, {"table_size": 31, "lanes": 2}),
    ("Worklist", 262, {"form": "Queue", "capacity": 13, "lanes": 2}),
]
requests = [
    request(
        leaf(name, params, "F32", "FloatArithmetic") if name == "SortNetwork"
        else leaf(name, params),
        target,
    )
    for name, target, params in catalog
]
chain = leaf("SerialChain", {"depth": 4})
band = leaf("SimdBand", {"lanes": 4})
requests.append(request(dict(combinator="ForkJoin", children=[chain, band]), 243))
requests.append(request(dict(
    combinator="Nest", depth=2, bounds="Triangular", perfect=False,
    children=[leaf("Compaction", {"keep_rate": 777, "lanes": 1})],
), 200))
requests.extend(
    (
        request(leaf("SerialChain", {"depth": 2}), 1),
        request(leaf("SerialChain", {"depth": 10}, "Q15", "IntegerArithmetic"), 90),
        request(leaf("IrregularFanIn", {"fan_ins": [1, 2]}), 200),
        request(leaf("SortNetwork", {"width": 8, "network": "OddEven"}, "I8"), 155),
        request(band, 121, 700),
    )
)
serial, serial_bytes = successful("serial", requests)
parallel, parallel_bytes = successful("parallel", list(reversed(requests)), 56)
assert serial == parallel
assert serial_bytes == parallel_bytes
admitted = {}
for row in serial:
    outcome = row["outcome"]
    identity = row["identity"]
    tree = identity["tree"]
    name = tree.get("archetype", tree.get("combinator"))
    if outcome["kind"] == "Admitted":
        admitted[name] = row
        for witness in outcome["witnesses"]:
            assert bool(witness["actors"]) == (name != "RandomDag"), row
        assert 4 * identity["target_size"] <= 5 * outcome["size"] <= 6 * identity["target_size"]
        assert len(outcome["graph_topology_signatures"]) >= 1
        continue
    attempts = outcome["attempts"]
    if identity["seed"] == 700:
        assert outcome["reason"] == "DuplicateTopology"
        assert len(attempts) == 1
    elif identity["target_size"] == 1:
        # The minimum chain has no smaller candidate, so it stops at once.
        assert outcome["reason"] == "SizeOutOfRange"
        assert len(attempts) == 1
        for attempt in attempts:
            assert attempt["reason"] == "SizeOutOfRange"
            assert set(attempt["files"]) == {"workload.c", "expected.txt"}
    else:
        assert outcome["reason"] == "ShapeNotPreserved", row
        assert len(attempts) == 1
        assert attempts[0]["reason"] == "ShapeNotPreserved", row
        assert set(attempts[0]["files"]) == {"workload.c", "expected.txt"}
assert set(admitted) == {name for name, _, _ in catalog} | {"ForkJoin"}
assert admitted["SimdBand"]["identity"]["seed"] == 432
dag_attempt, = admitted["RandomDag"]["outcome"]["attempts"]
assert dag_attempt["emission"][0]["dag_edges"] == 18  # 28 * 625 / 1000 = 17.5
left, right = admitted["ForkJoin"]["outcome"]["witnesses"]
assert left["actors"] and right["actors"]
assert set(left["actors"]).isdisjoint(right["actors"])

folded_sort = next(
    row for row in serial
    if row["identity"]["tree"].get("archetype") == "SortNetwork"
    and row["identity"]["tree"]["element"] == "I8"
)
source = (root / "serial" / folded_sort["outcome"]["attempts"][0]["files"]["workload.c"]["path"]).resolve()
sort_check = root / "sort-values.c"
sort_check.write_text(f"""#define main workload_main
#include "{source}"
#undef main
int main(void) {{
  initialize();
  const u8 input[] = {{7, 1, 3, 3, 0, 4, 2, 6}};
  const u8 sorted[] = {{0, 1, 2, 3, 3, 4, 6, 7}};
  for (unsigned i = 0; i < 8; ++i) storage_a0[i] = input[i];
  kernel(storage_a0, storage_b0, storage_ix0, storage_out0);
  for (unsigned i = 0; i < 8; ++i)
    if (storage_out0[i] != sorted[i]) return 1;
  return 0;
}}
""")
sort_host = root / "sort-values"
subprocess.run([clang, "-std=c17", "-O2", str(sort_check), "-o", str(sort_host)], check=True)
subprocess.run([str(sort_host)], check=True)

memory_rows, _ = successful(
    "typed-memory",
    [
        request(leaf("Gather", {"pattern": "Random", "lanes": 1}, "F32", "FloatArithmetic"), 130),
        request(leaf("Compaction", {"keep_rate": 777, "lanes": 1}, "F32", "FloatArithmetic"), 169),
    ],
)
for row in memory_rows:
    assert row["outcome"]["kind"] == "Admitted", row
    assert row["outcome"]["witnesses"][0]["actors"], row

# Every lane of a loop motif keeps its own loads, arithmetic and store after
# the frontend: compiled size rises by at least that much with each lane.
lane_motifs = [(name, params) for name, _, params in catalog if name in (
    "BitSerial", "Compaction", "DataDependentLoop", "Gather", "MemoryCarried",
    "ScatterUpdate", "Strided", "TableLookup", "Worklist")]
assert len(lane_motifs) == 9
lane_rows, _ = successful("lanes", [
    request(leaf(name, {**params, "lanes": lanes}), 1)
    for name, params in lane_motifs for lanes in (1, 2, 3)
], 27)
lane_sizes = {}
for row in lane_rows:
    tree = row["identity"]["tree"]
    lane_sizes.setdefault(tree["archetype"], {})[tree["parameters"]["lanes"]] = (
        row["outcome"]["attempts"][0]["observed_size"])
for name, sizes in lane_sizes.items():
    assert all(sizes[lanes + 1] - sizes[lanes] >= 8 for lanes in (1, 2)), (name, sizes)


def kernel_accesses(ir, regions):
    """(kind, buffer, region) of every load and store in the optimized kernel
    whose address is a kernel buffer at a constant region offset."""
    header, body = re.search(r"^define [^\n]*@kernel\(([^\n]*)\{\n(.*?)^\}", ir, re.S | re.M).groups()
    buffers = re.findall(r"%(\w+)(?=[,)])", header.split(" #")[0])
    definitions = {}
    for line in body.splitlines():
        match = re.match(r"\s*%([\w.]+) = (.*)", line)
        if match:
            definitions[match.group(1)] = re.sub(r", (!|align ).*", "", match.group(2))
    widths = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "half": 2, "float": 4, "double": 8}
    length, element = re.search(r"@storage_out0 = [^\[]*\[(\d+) x (\w+)\]", ir).groups()
    region_bytes = int(length) // regions * widths[element]

    def width(kind):
        array = re.fullmatch(r"\[(\d+) x (\w+)\]", kind)
        return int(array.group(1)) * widths[array.group(2)] if array else widths[kind]

    def offset(value, seen=()):
        """The constant part of an integer index."""
        if re.fullmatch(r"-?\d+", value):
            return int(value)
        if value in seen or value[1:] not in definitions:
            return 0
        seen += (value,)
        match = re.match(
            r"(\w+)(?: (?:nuw|nsw|disjoint|nneg))* i\d+ ([^,]+)(?:, ([^,]+))?(?: to .*)?$",
            definitions[value[1:]])
        if not match:
            phi = re.match(r"phi \w+ \[ ([^,]+),", definitions[value[1:]])
            return offset(phi.group(1), seen) if phi else 0
        operation, left, right = match.groups()
        if operation in ("add", "or") and right:
            return offset(left, seen) + offset(right, seen)
        if operation in ("zext", "sext", "trunc"):
            return offset(left, seen)
        if operation == "shl" and right and right.isdigit():
            return offset(left, seen) << int(right)
        if operation == "mul" and right and right.isdigit():
            return offset(left, seen) * int(right)
        return 0

    def address(value, seen=()):
        """The buffer and constant byte offset of a pointer."""
        if value[1:] in buffers:
            return value[1:], 0
        if value in seen or value[1:] not in definitions:
            return None
        seen += (value,)
        definition = definitions[value[1:]]
        element = re.match(
            r"getelementptr (?:inbounds |nuw |nusw )*(.+?), ptr (%[\w.]+)(?:, i\d+ ([^,]+))?",
            definition)
        if element:
            base = address(element.group(2), seen)
            index = element.group(3)
            return base and (base[0], base[1] + (width(element.group(1)) * offset(index, seen) if index else 0))
        phi = re.match(r"phi ptr \[ ([^,]+),", definition)
        return address(phi.group(1), seen) if phi else None

    accesses = set()
    for line in body.splitlines():
        pointers = []
        load = re.search(r"= load \w+, ptr (%[\w.]+)", line)
        if load:
            pointers.append(("load", load.group(1)))
        store = re.search(r"store \w+ [^,]+, ptr (%[\w.]+)", line)
        if store:
            pointers.append(("store", store.group(1)))
        copy = re.search(r"@llvm\.mem(?:cpy|move|set)\.[\w.]+\(ptr [^%]*(%[\w.]+), (?:ptr [^%]*(%[\w.]+))?", line)
        if copy:
            pointers.append(("store", copy.group(1)))
            if copy.group(2):
                pointers.append(("load", copy.group(2)))
        for kind, pointer in pointers:
            target = address(pointer)
            if target:
                accesses.add((kind, target[0], target[1] // region_bytes))
    return accesses


# Each lane loads and stores its own region of every buffer after the
# frontend. Only the loop exit of a data-dependent loop is shared control.
shared_control = {("DataDependentLoop", "ix0")}
flags = [flag for flag in json.loads((root / "lanes" / "manifest.json").read_text())["frontend"]["flags"]
         if "<attempt-directory>" not in flag]
for row in lane_rows:
    tree = row["identity"]["tree"]
    if tree["parameters"]["lanes"] != 3:
        continue
    source = root / "lanes" / row["outcome"]["attempts"][0]["files"]["workload.c"]["path"]
    ir = subprocess.run([loom_cc, *flags, str(source), "-o", "-"],
                        check=True, capture_output=True, text=True).stdout
    regions = {}
    for kind, buffer, region in kernel_accesses(ir, 3):
        regions.setdefault((kind, buffer), set()).add(region)
    assert any(kind == "store" for kind, _ in regions), (tree, regions)
    for (kind, buffer), touched in regions.items():
        lanes = {0} if (tree["archetype"], buffer) in shared_control else {0, 1, 2}
        assert touched == lanes, (tree["archetype"], kind, buffer, touched)


def window(target):
    return (4 * target + 4) // 5, 6 * target // 5


def sized_lanes(lanes, observed, other_lanes, other_observed, target):
    """The spec's retry for one degree-1 parameter, exactly, in lanes 1-32."""
    low, high = window(target)
    grow = observed < low
    goal = low if grow else high
    proportional = Fraction(lanes * (goal - observed), observed)
    step = proportional if other_observed is None else Fraction(
        (lanes - other_lanes) * (goal - observed), observed - other_observed)
    step = max(min(step, 4 * abs(proportional)), -4 * abs(proportional))
    value = math.ceil(lanes + step) if grow else math.floor(lanes + step)
    return min(max(value, 1), 32)


# A loop motif that misses its window grows its lanes until it lands in it.
# The third attempt follows the secant through the first two observations,
# which differs from the proportional step for this request.
rescaled_rows, _ = successful("rescaled", [request(leaf("Strided", {"stride": 7, "lanes": 1}), 220)])
rescaled = rescaled_rows[0]["outcome"]
attempts = [(a["realized_parameters"]["parameters"]["lanes"], a.get("observed_size"))
            for a in rescaled["attempts"]]
assert rescaled["kind"] == "Admitted" and len(attempts) >= 3, attempts
assert rescaled["attempts"][0]["reason"] == "SizeOutOfRange", attempts
assert all(left[0] < right[0] for left, right in zip(attempts, attempts[1:])), attempts
low, high = window(220)
assert low <= attempts[-1][1] <= high, attempts
(first, first_size), (second, second_size), (third, _) = attempts[:3]
assert second == sized_lanes(first, first_size, None, None, 220), attempts
secant = sized_lanes(second, second_size, first, first_size, 220)
assert secant != sized_lanes(second, second_size, None, None, 220), attempts
assert third == secant, attempts

# Moving both branches together steps over the window, so a branch moves alone.
butterfly = leaf("Butterfly", {"points": 8})
mixed_rows, _ = successful("mixed", [request(dict(combinator="ForkJoin", children=[butterfly, butterfly]), 965)])
mixed = mixed_rows[0]["outcome"]
points = [tuple(child["parameters"]["points"] for child in a["realized_parameters"]["children"])
          for a in mixed["attempts"]]
assert mixed["kind"] == "Admitted" and points == [(8, 8), (16, 16), (8, 16)], (points, mixed)

result, output = generate("bad-domain", [request(leaf("SerialChain", {"depth": 257}), 38)])
assert result.returncode and "InvalidDomain" in result.stderr and not output.exists()
impossible_scatter = leaf("ScatterUpdate", {"bins": 6, "conflict_rate": 300, "lanes": 1})
result, output = generate(
    "bad-scatter-domain",
    [requests[0], request(dict(combinator="ForkJoin", children=[chain, impossible_scatter]), 243)],
)
assert result.returncode and "InvalidDomain" in result.stderr and not output.exists()
result, output = generate(
    "bad-family", [request(leaf("SerialChain", {"depth": 2}, "I32", "Transcendental"), 38)]
)
assert result.returncode and "UnsupportedFrontend" in result.stderr and not output.exists()
result, output = generate("bad-host", requests[:1], compiler=shutil.which("true"))
assert result.returncode and "profile mismatch" in result.stderr and not output.exists()
other_driver = root / "unsupported-frontend"
other_driver.write_text("#!/bin/sh\nprintf 'other-revision\\n'\n")
other_driver.chmod(0o755)
result, output = generate("bad-frontend", requests[:1], driver=str(other_driver))
assert result.returncode and "frontend revision differs" in result.stderr and not output.exists()

failing_driver = root / "compile-failure-frontend"
real_driver = shlex.quote(shutil.which(loom_cc))
failing_driver.write_text(f"""#!/bin/sh
case "$1" in
    --loom-frontend-revision|--loom-frontend-libraries|--version) exec {real_driver} "$@" ;;
esac
printf 'catalog controlled compilation failure\n' >&2
exit 42
""")
failing_driver.chmod(0o755)
failed_rows, _ = successful("compile-failed", requests[:1], driver=str(failing_driver))
failed = failed_rows[0]["outcome"]
assert failed["kind"] == "Rejected" and failed["reason"] == "CompileFailed", failed
attempt, = failed["attempts"]
assert attempt["reason"] == "CompileFailed", attempt
assert "exited 42" in attempt["diagnostic"], attempt
assert "catalog controlled compilation failure" in attempt["diagnostic"], attempt
assert set(attempt["files"]) == {"workload.c"}, attempt
assert not list((root / "compile-failed").rglob("expected.txt"))

xor = request(leaf("SimdBand", {"lanes": 4}), 121)
add = request(leaf("SimdBand", {"lanes": 4}, operations="IntegerArithmetic"), 121)
xor_rows, _ = successful("xor", [xor])
add_rows, _ = successful("add", [add])
xor, add = xor_rows[0]["outcome"], add_rows[0]["outcome"]
assert xor["kind"] == add["kind"] == "Admitted"
assert xor["dataflow_signature"] != add["dataflow_signature"]
assert xor["opcode_free_topology_signature"] == add["opcode_free_topology_signature"]
assert [graph["signature"] for graph in xor["graph_topology_signatures"]] == [
    graph["signature"] for graph in add["graph_topology_signatures"]
]
