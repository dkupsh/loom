// RUN: loom-lower %s -o %t.mlir
// RUN: loom-dfg-sim %t.mlir --graph reused_selector --arg 0=true --arg 1=true --arg 2=2 --arg 3=3 --memref 4=5,7,9 --output %t.all.json
// RUN: FileCheck %s --check-prefix=ALL < %t.all.json
// RUN: loom-dfg-sim %t.mlir --graph reused_selector --arg 0=false --arg 1=true --arg 2=2 --arg 3=3 --memref 4=5,7,9 --output %t.middle.json
// RUN: FileCheck %s --check-prefix=MIDDLE < %t.middle.json
// RUN: loom-dfg-sim %t.mlir --graph reused_selector --arg 0=true --arg 1=false --arg 2=2 --arg 3=3 --memref 4=5,7,9 --output %t.reused.json
// RUN: FileCheck %s --check-prefix=REUSED < %t.reused.json

// The final conditional reuses the first selector. Its projections depend
// on earlier merges and must not be required to prove those merges.
// ALL: "final_outputs": [
// ALL-NEXT: "none",
// ALL-NEXT: "i32:39"
// ALL: "status": "pass"
// MIDDLE: "final_outputs": [
// MIDDLE-NEXT: "none",
// MIDDLE-NEXT: "i32:15"
// MIDDLE: "status": "pass"
// REUSED: "final_outputs": [
// REUSED-NEXT: "none",
// REUSED-NEXT: "i32:27"
// REUSED: "status": "pass"

dataflow.graph private @reused_selector(
    %start: none, %a: i1, %b: i1, %count: index, %initial: i32,
    %input: memref<3xi32>) -> i32
    attributes {input_segments = array<i32: 4, 0, 1>,
                result_segments = array<i32: 1, 0, 0>} {
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %r0 = scf.if %a -> i32 {
    %sum = scf.for %i = %zero to %count step %one
        iter_args(%acc = %initial) -> i32 {
      %loaded = memref.load %input[%i] : memref<3xi32>
      %tot = arith.addi %acc, %loaded : i32
      scf.yield %tot : i32
    }
    scf.yield %sum : i32
  } else {
    scf.yield %initial : i32
  }
  %r1 = scf.if %b -> i32 {
    %sum = scf.for %i = %zero to %count step %one
        iter_args(%acc = %r0) -> i32 {
      %loaded = memref.load %input[%i] : memref<3xi32>
      %tot = arith.addi %acc, %loaded : i32
      scf.yield %tot : i32
    }
    scf.yield %sum : i32
  } else {
    scf.yield %r0 : i32
  }
  %r2 = scf.if %a -> i32 {
    %sum = scf.for %i = %zero to %count step %one
        iter_args(%acc = %r1) -> i32 {
      %loaded = memref.load %input[%i] : memref<3xi32>
      %tot = arith.addi %acc, %loaded : i32
      scf.yield %tot : i32
    }
    scf.yield %sum : i32
  } else {
    scf.yield %r1 : i32
  }
  dataflow.graph.return %start, %r2 : none, i32
}
