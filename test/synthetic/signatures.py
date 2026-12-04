"""Check the multigraph digest using a fixed independent edge list."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

scratch, tool = sys.argv[1:]
directory = Path(scratch)
directory.mkdir(exist_ok=True)


def u64(value):
    return struct.pack("<Q", value)


def sha(data):
    return hashlib.sha256(data).digest()


def reference_signature(num_vertices, edges):
    incoming = [[src for src, dst in edges if dst == vertex] for vertex in range(num_vertices)]
    outgoing = [[dst for src, dst in edges if src == vertex] for vertex in range(num_vertices)]
    colors = [sha(u64(len(pred)) + u64(len(succ))) for pred, succ in zip(incoming, outgoing)]
    while True:
        distinct = len(set(colors))
        colors = [
            sha(
                previous
                + u64(len(pred))
                + b"".join(sorted(colors[src] for src in pred))
                + u64(len(succ))
                + b"".join(sorted(colors[dst] for dst in succ))
            )
            for previous, pred, succ in zip(colors, incoming, outgoing)
        ]
        if distinct == len(set(colors)):
            return sha(u64(num_vertices) + b"".join(sorted(colors))).hex()


def graph(name, reverse=False, op="arith.addi", repeated=True):
    constants = [
        "%x = dataflow.constant %start {const_value = 1 : i32} : i32",
        "%y = dataflow.constant %start {const_value = 2 : i32} : i32",
    ]
    if reverse:
        constants.reverse()
    return f"""
    dataflow.graph private @{name}(%start: none) -> i32
        attributes {{input_segments = array<i32: 0, 0, 0>,
                    result_segments = array<i32: 1, 0, 0>}} {{
      {constants[0]}
      {constants[1]}
      %v = {op} %x, %{('x' if repeated else 'y')} : i32
      %r:2 = dataflow.sync %start, %v : (none, i32) -> (none, i32)
      dataflow.graph.return values(%r#1 : i32) streams() memories()
                            complete(%r#0 : none)
    }}
    """


def launches(dep):
    completion = (
        "dataflow.graph.wait %da, %db : none, none\n"
        "      dataflow.thread.yield %da, %db : none, none"
        if dep == "c"
        else "dataflow.thread.yield %db : none"
    )
    return f"""
    dataflow.thread private @thread domain(#dataflow.thread_domain<dense>)() ctrl (%c: none) {{
      %a, %da = dataflow.graph.launch @g deps(%c) values() stream_inputs()
                memories() stream_outputs() : (none) -> (i32, none)
      %b, %db = dataflow.graph.launch @h deps(%{dep}) values() stream_inputs()
                memories() stream_outputs() : (none) -> (i32, none)
      {completion}
    }}
    func.func private @host() {{
      %t = dataflow.thread.launch @thread() : () -> !dataflow.thread_token
      return
    }}
    """


def signatures(name, body):
    source = directory / f"{name}.mlir"
    source.write_text("module {" + body + "}\n")
    return json.loads(subprocess.check_output([tool, "signatures", source]))


parallel = [(0, 2), (0, 2), (2, 3), (3, 4), (3, 4)]
single = [(0, 2), (1, 2), (2, 3), (3, 4), (3, 4)]
separate = parallel + [(u + 5, v + 5) for u, v in single]

first = signatures("parallel", graph("g"))
permuted = signatures("permuted", graph("g", reverse=True))
changed_opcode = signatures("changed-opcode", graph("g", op="arith.xori"))
changed_arcs = signatures("changed-arcs", graph("g", repeated=False))
# Size counts graph-body actors: two constants, the add and the sync, not the
# graph definition or its return.
for result in (first, permuted, changed_opcode):
    assert result["size"] == 4
    assert result["opcode_free_topology_signature"] == reference_signature(5, parallel)
assert first["dataflow_signature"] == permuted["dataflow_signature"]
assert first["dataflow_signature"] != changed_opcode["dataflow_signature"]
assert changed_arcs["opcode_free_topology_signature"] == reference_signature(5, single)

bodies = graph("g") + graph("h", repeated=False)
independent = signatures("independent", bodies + launches("c"))
dependent = signatures("dependent", bodies + launches("da"))
# Launch wiring, the thread and the host function are outside every graph
# body, so programs that differ only there have the same size.
assert (independent["size"], dependent["size"]) == (8, 8)
for result in (independent, dependent):
    assert result["opcode_free_topology_signature"] == reference_signature(10, separate)
    assert {row["signature"] for row in result["graph_topology_signatures"]} == {
        reference_signature(5, parallel), reference_signature(5, single)
    }
assert independent["dataflow_signature"] != dependent["dataflow_signature"]
