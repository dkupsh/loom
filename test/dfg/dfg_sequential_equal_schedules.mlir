// RUN: loom-lower %s -o %t.mlir
// RUN: loom-dfg-sim %t.mlir --graph sequential_equal_schedules --arg 0=3 --arg 1=1 --memref 2=2,3,4 --memref 3=0,0,0 --output %t.multiple.json
// RUN: FileCheck %s --check-prefix=MULTIPLE < %t.multiple.json
// RUN: loom-dfg-sim %t.mlir --graph sequential_equal_schedules --arg 0=0 --arg 1=1 --memref 2=2,3,4 --memref 3=0,0,0 --output %t.empty.json
// RUN: FileCheck %s --check-prefix=EMPTY < %t.empty.json

// The second schedule has the same bounds as the first. Its execution and
// read precondition depend on the first close, so proving the first read
// carry must not require a recurrence from the second schedule.
// MULTIPLE: "final_memory_state": {
// MULTIPLE: "arg3": [
// MULTIPLE-NEXT: "i32:20",
// MULTIPLE-NEXT: "i32:30",
// MULTIPLE-NEXT: "i32:40"
// MULTIPLE: "status": "pass"
// EMPTY: "final_memory_state": {
// EMPTY: "arg3": [
// EMPTY-NEXT: "i32:0",
// EMPTY-NEXT: "i32:0",
// EMPTY-NEXT: "i32:0"
// EMPTY: "status": "pass"

dataflow.graph private @sequential_equal_schedules(
    %start: none, %limit: i64, %seed: i32,
    %input: memref<3xi32> {llvm.noalias},
    %output: memref<3xi32> {llvm.noalias}) -> ()
    attributes {input_segments = array<i32: 2, 0, 2>,
                result_segments = array<i32: 0, 0, 0>} {
  %zero = dataflow.constant %start {const_value = 0 : i64} : i64
  %one = dataflow.constant %start {const_value = 1 : i64} : i64
  %i, %first = dataflow.stream %zero, %limit, %one step add while slt : i64
  %first_ctrl = dataflow.invariant %first, %start : none
  %first_events:2 = dataflow.demux %first, %first_ctrl : (i1, none) -> (none, none)
  %sum = dataflow.carry %first, %seed, %next_sum : i32
  %values:2 = dataflow.demux %first, %sum : (i1, i32) -> (i32, i32)
  %first_reads = dataflow.carry %first, %start, %first_done : none
  %read_events:2 = dataflow.demux %first, %first_reads : (i1, none) -> (none, none)
  %first_index = arith.index_cast %i : i64 to index
  %read_ctrl:2 = dataflow.sync %first_events#1, %read_events#1 : (none, none) -> (none, none)
  %item, %first_done = dataflow.load %input[%first_index] %read_ctrl#0 : memref<3xi32>
  %next_sum = arith.addi %values#1, %item : i32

  %j, %second = dataflow.stream %zero, %limit, %one step add while slt : i64
  %second_ctrl = dataflow.invariant %second, %first_events#0 : none
  %second_events:2 = dataflow.demux %second, %second_ctrl : (i1, none) -> (none, none)
  %capture = dataflow.invariant %second, %values#0 : i32
  %capture_phase, %factor = dataflow.gate %second, %capture : i32
  %capture_events:2 = dataflow.demux %capture_phase, %factor : (i1, i32) -> (i32, i32)
  %second_precondition = dataflow.invariant %second, %read_events#0 : none
  %precondition_events:2 = dataflow.demux %second, %second_precondition : (i1, none) -> (none, none)
  %second_reads = dataflow.carry %second, %read_events#0, %second_done : none
  %second_read_events:2 = dataflow.demux %second, %second_reads : (i1, none) -> (none, none)
  %writes = dataflow.carry %second, %start, %stored : none
  %write_events:2 = dataflow.demux %second, %writes : (i1, none) -> (none, none)
  %second_index = arith.index_cast %j : i64 to index
  %element_ctrl:2 = dataflow.sync %second_events#1, %precondition_events#1 : (none, none) -> (none, none)
  %element, %second_done = dataflow.load %input[%second_index] %element_ctrl#0 : memref<3xi32>
  %scaled = arith.muli %element, %factor : i32
  %stored = dataflow.store %output[%second_index] %scaled %element_ctrl#0 : memref<3xi32>
  %active = arith.cmpi slt, %zero, %limit : i64
  %exit_lanes:2 = dataflow.demux %active, %second_events#0 : (i1, none) -> (none, none)
  %close:2 = dataflow.sync %exit_lanes#1, %capture_events#0 : (none, i32) -> (none, i32)
  %complete = dataflow.mux %active, %exit_lanes#0, %close#0 : (i1, none, none) -> none
  dataflow.graph.return values() streams() memories()
      complete(%complete, %second_read_events#0, %write_events#0 : none, none, none)
}
