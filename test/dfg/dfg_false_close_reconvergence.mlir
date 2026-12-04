// RUN: split-file %s %t
// RUN: loom-dfg-sim %t/reconvergent.mlir --graph proof --arg 0=0 --arg 1=0 --arg 2=1 --output %t/pass.json
// RUN: FileCheck --check-prefix=COVERED %s < %t/pass.json
// RUN: not loom-dfg-sim %t/ambiguous.mlir --graph proof --arg 0=0 --arg 1=0 --arg 2=1 --output %t/fail.json 2>&1 | FileCheck --check-prefix=CONFLICT %s

// A failed selector-free cone reconverges through a chain of syncs. The
// separate close route uses a synchronized copy and a duplicate compare.
// Both correspond to %a, but the close route commits them independently.
// COVERED: "status": "pass"
// CONFLICT: retirement frontier does not cover close/reset of 'dataflow.stream'

//--- reconvergent.mlir
module {
  dataflow.graph private @proof(
      %start: none, %lb: i16, %ub: i16, %step: i16) -> ()
      attributes {input_segments = array<i32: 3, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %iv, %phase = dataflow.stream %lb, %ub, %step step add while slt : i16
    %held = dataflow.invariant %phase, %start : none
    %close:2 = dataflow.demux %phase, %held : (i1, none) -> (none, none)

    %a = arith.cmpi slt, %lb, %ub : i16
    %b:2 = dataflow.sync %a, %start : (i1, none) -> (i1, none)
    %c = arith.cmpi slt, %lb, %ub : i16

    %inner = dataflow.mux %c, %start, %close#0 : (i1, none, none) -> none
    %outer = dataflow.mux %b#0, %inner, %start : (i1, none, none) -> none
    %dead = dataflow.mux %a, %start, %start : (i1, none, none) -> none
    %diamond0:8 = dataflow.sync %start, %start, %start, %start, %start, %start, %start, %start
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond1:8 = dataflow.sync %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0, %diamond0#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond2:8 = dataflow.sync %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0, %diamond1#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond3:8 = dataflow.sync %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0, %diamond2#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond4:8 = dataflow.sync %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0, %diamond3#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond5:8 = dataflow.sync %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0, %diamond4#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond6:8 = dataflow.sync %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0, %diamond5#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond7:8 = dataflow.sync %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0, %diamond6#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond8:8 = dataflow.sync %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0, %diamond7#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond9:8 = dataflow.sync %diamond8#0, %diamond8#0, %diamond8#0, %diamond8#0, %diamond8#0, %diamond8#0, %diamond8#0, %diamond8#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond10:8 = dataflow.sync %diamond9#0, %diamond9#0, %diamond9#0, %diamond9#0, %diamond9#0, %diamond9#0, %diamond9#0, %diamond9#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %diamond11:8 = dataflow.sync %diamond10#0, %diamond10#0, %diamond10#0, %diamond10#0, %diamond10#0, %diamond10#0, %diamond10#0, %diamond10#0
        : (none, none, none, none, none, none, none, none)
        -> (none, none, none, none, none, none, none, none)
    %root:3 = dataflow.sync %diamond11#0, %outer, %dead
        : (none, none, none) -> (none, none, none)
    dataflow.graph.return values() streams() memories() complete(%root#0 : none)
  }
}

//--- ambiguous.mlir
// %b and %c each correspond to %a but not to each other. Each completion
// root commits them to opposite lanes before it asks for %a, one root in each
// order. Taking the first corresponding commitment found would accept one of
// the two roots whatever the lookup order; agreeing with every corresponding
// commitment rejects both.
module {
  dataflow.graph private @proof(
      %start: none, %lb: i16, %ub: i16, %step: i16) -> ()
      attributes {input_segments = array<i32: 3, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %iv, %phase = dataflow.stream %lb, %ub, %step step add while slt : i16
    %held = dataflow.invariant %phase, %start : none
    %close:2 = dataflow.demux %phase, %held : (i1, none) -> (none, none)

    %a = arith.cmpi slt, %lb, %ub : i16
    %b:2 = dataflow.sync %a, %start : (i1, none) -> (i1, none)
    %c = arith.cmpi slt, %lb, %ub : i16
    %a_check = dataflow.mux %a, %close#0, %start : (i1, none, none) -> none

    %c_true = dataflow.mux %c, %start, %a_check : (i1, none, none) -> none
    %b_false = dataflow.mux %b#0, %c_true, %start : (i1, none, none) -> none
    %c_false = dataflow.mux %c, %a_check, %start : (i1, none, none) -> none
    %b_true = dataflow.mux %b#0, %start, %c_false : (i1, none, none) -> none
    dataflow.graph.return values() streams() memories()
        complete(%b_false, %b_true : none, none)
  }
}
