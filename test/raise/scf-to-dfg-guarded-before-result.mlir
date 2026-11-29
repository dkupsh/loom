// RUN: loom-lower %s -o %t.mlir
// RUN: loom-dfg-sim %t.mlir --graph guarded_before --arg 0=true --arg 1=2 --arg 2=2 --arg 3=3 --memref 4=5,7,9 --memref 5=99,99,99 --output %t.multiple.json
// RUN: FileCheck %s --check-prefix=MULTIPLE < %t.multiple.json
// RUN: loom-dfg-sim %t.mlir --graph guarded_before --arg 0=true --arg 1=0 --arg 2=0 --arg 3=3 --memref 4=5,7,9 --memref 5=99,99,99 --output %t.empty.json
// RUN: FileCheck %s --check-prefix=EMPTY < %t.empty.json
// RUN: loom-dfg-sim %t.mlir --graph guarded_before --arg 0=true --arg 1=2 --arg 2=0 --arg 3=3 --memref 4=5,7,9 --memref 5=99,99,99 --output %t.empty-inner.json
// RUN: FileCheck %s --check-prefix=EMPTY-INNER < %t.empty-inner.json
// RUN: loom-dfg-sim %t.mlir --graph guarded_before --arg 0=false --arg 1=2 --arg 2=2 --arg 3=3 --memref 4=5,7,9 --memref 5=99,99,99 --output %t.untaken.json
// RUN: FileCheck %s --check-prefix=UNTAKEN < %t.untaken.json
// RUN: sed -E 's/(arith.cmpi )slt(, .* : i(32|64))/\1sle\2/' %t.mlir > %t.bad-guard.mlir
// RUN: not loom-lower %t.bad-guard.mlir -o %t.invalid.mlir 2>&1 | FileCheck %s --check-prefix=BAD-GUARD

// The last before firing still executes the nested loop and stores its value.
// With an empty inner range the close join must bypass the unopened capture.
// MULTIPLE: "final_memory_state": {
// MULTIPLE: "arg5": [
// MULTIPLE-NEXT: "i32:18",
// MULTIPLE-NEXT: "i32:36",
// MULTIPLE-NEXT: "i32:54"
// MULTIPLE: "final_outputs": [
// MULTIPLE-NEXT: "none",
// MULTIPLE-NEXT: "i32:54"
// MULTIPLE: "status": "pass"
// EMPTY: "final_memory_state": {
// EMPTY: "arg5": [
// EMPTY-NEXT: "i32:0",
// EMPTY-NEXT: "i32:99",
// EMPTY-NEXT: "i32:99"
// EMPTY: "final_outputs": [
// EMPTY-NEXT: "none",
// EMPTY-NEXT: "i32:0"
// EMPTY: "status": "pass"
// EMPTY-INNER: "final_memory_state": {
// EMPTY-INNER: "arg5": [
// EMPTY-INNER-NEXT: "i32:0",
// EMPTY-INNER-NEXT: "i32:0",
// EMPTY-INNER-NEXT: "i32:0"
// EMPTY-INNER: "final_outputs": [
// EMPTY-INNER-NEXT: "none",
// EMPTY-INNER-NEXT: "i32:0"
// EMPTY-INNER: "status": "pass"
// UNTAKEN: "final_memory_state": {
// UNTAKEN: "arg5": [
// UNTAKEN-NEXT: "i32:99",
// UNTAKEN-NEXT: "i32:99",
// UNTAKEN-NEXT: "i32:99"
// UNTAKEN: "final_outputs": [
// UNTAKEN-NEXT: "none",
// UNTAKEN-NEXT: "i32:0"
// UNTAKEN: "status": "pass"
// BAD-GUARD: graph @guarded_before value output #0 is not statically exact-one

module {
  dataflow.graph private @guarded_before(
      %start: none, %enabled: i1, %outer: index, %inner: index, %delta: i32,
      %input: memref<3xi32> {llvm.noalias},
      %output: memref<3xi32> {llvm.noalias}) -> i32
      attributes {input_segments = array<i32: 4, 0, 2>,
                  result_segments = array<i32: 1, 0, 0>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %seed = arith.constant 0 : i32
    %value = scf.if %enabled -> (i32) {
      %final:2 = scf.while (%i = %zero, %sum = %seed)
          : (index, i32) -> (index, i32) {
        %acc = scf.for %j = %zero to %inner step %one
            iter_args(%running = %sum) -> i32 {
          %item = memref.load %input[%j] : memref<3xi32>
          %biased = arith.addi %item, %delta : i32
          %next = arith.addi %running, %biased : i32
          scf.yield %next : i32
        }
        memref.store %acc, %output[%i] : memref<3xi32>
        %continue = arith.cmpi slt, %i, %outer : index
        scf.condition(%continue) %i, %acc : index, i32
      } do {
      ^bb0(%i: index, %acc: i32):
        %next = arith.addi %i, %one : index
        scf.yield %next, %acc : index, i32
      }
      scf.yield %final#1 : i32
    } else {
      scf.yield %seed : i32
    }
    dataflow.graph.return %start, %value : none, i32
  }
}
