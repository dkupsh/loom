// RUN: not loom-dfg-sim %s --graph proof --arg 0=0 --arg 1=0 --arg 2=1 --output %t.json 2>&1 | FileCheck %s

// Each route reaches the same failed mux, whose selector keeps the
// routes outside the selector-free failure cache.
// CHECK: error: validation budget exceeded

module {
  dataflow.graph private @proof(
      %start: none, %lb: i16, %ub: i16, %step: i16) -> ()
      attributes {input_segments = array<i32: 3, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %iv, %phase = dataflow.stream %lb, %ub, %step step add while slt : i16
    %selector = arith.cmpi slt, %lb, %ub : i16
    %route = dataflow.mux %selector, %start, %start : (i1, none, none) -> none
    %diamond0:8 = dataflow.sync %route, %route, %route, %route, %route, %route, %route, %route
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond1:8 = dataflow.sync %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond2:8 = dataflow.sync %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond3:8 = dataflow.sync %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond4:8 = dataflow.sync %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond5:8 = dataflow.sync %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond6:8 = dataflow.sync %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond7:8 = dataflow.sync %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0
        : (none, none, none, none, none, none, none, none) -> (none, none, none, none, none, none, none, none)
    %diamond8:4 = dataflow.sync %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0
        : (none, none, none, none) -> (none, none, none, none)
    dataflow.graph.return values() streams() memories() complete(%diamond8#0 : none)
  }
}
