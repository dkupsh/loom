// RUN: split-file %s %t
// RUN: loom-raise-opt --loom-lower-graph-memory %t/local.mlir | FileCheck %s
// RUN: loom-raise-opt --loom-lower-graph-memory %t/wide-iv.mlir | FileCheck %s --check-prefix=WIDE
// RUN: not loom-raise-opt --loom-lower-graph-memory %t/escape.mlir 2>&1 | FileCheck %s --check-prefix=ESCAPE

// The i32 field starts four bytes into the object. Its typed view and the
// byte view refer to the same padded allocation, so its load follows the
// overlapping byte store.
// CHECK-LABEL: dataflow.graph private @padded
// CHECK: %[[BYTES:.*]] = memref.alloc() alignment = 8 : memref<8xi8>
// CHECK: %[[BYTE_VIEW:.*]] = memref.view %[[BYTES]][{{.*}}][] : memref<8xi8> to memref<8xi8>
// CHECK: %[[WORD_VIEW:.*]] = memref.view %[[BYTES]][{{.*}}][] : memref<8xi8> to memref<2xi32>
// CHECK: %[[WORD_WRITE:.*]] = dataflow.store %[[WORD_VIEW]]
// CHECK: %[[BYTE_WRITE:.*]] = dataflow.store %[[BYTE_VIEW]][{{.*}}] {{.*}} %[[WORD_WRITE]]
// CHECK: dataflow.load %[[WORD_VIEW]][{{.*}}] %[[BYTE_WRITE]]
// CHECK-NOT: llvm.alloca
// CHECK-NOT: llvm.load
// CHECK-NOT: llvm.store

//--- local.mlir
module attributes {
  llvm.data_layout = "e-p:64:64-i32:32",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>
} {
  dataflow.graph private @padded(%start: none, %value: i32, %byte: i8) -> i32
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 1, 0, 0>} {
    %one = arith.constant 1 : i32
    %object = llvm.alloca %one x !llvm.struct<(i8, i32)>
        {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %word = llvm.getelementptr inbounds %object[0, 1]
        : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i8, i32)>
    llvm.store %value, %word : i32, !llvm.ptr
    llvm.store %byte, %word : i8, !llvm.ptr
    %loaded = llvm.load %word : !llvm.ptr -> i32
    dataflow.graph.return values(%loaded : i32) streams() memories() complete(%start : none)
  }
}

// The source loop uses native i64 pointer indices. The proven finite local
// displacement still fits the configured graph index type.
// WIDE-LABEL: dataflow.graph private @wide_induction
// WIDE: memref.alloc() alignment = 4 : memref<8xi8>
// WIDE: dataflow.store
// WIDE-NOT: llvm.alloca
// WIDE-NOT: llvm.store
// WIDE-LABEL: dataflow.graph private @bounded_branch_offsets
// WIDE: %[[VIEW:.*]] = memref.view
// WIDE: dataflow.store %[[VIEW]]
// WIDE: arith.addi {{%[^ ]+, %[^ ]+}} : i64
// WIDE: dataflow.store %[[VIEW]]
// WIDE-NOT: llvm.alloca
// WIDE-NOT: llvm.store

//--- wide-iv.mlir
module attributes {
  llvm.data_layout = "e-p:64:64",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 32>>
} {
  dataflow.graph private @wide_induction(%start: none) -> () {
    %count = arith.constant 1 : i32
    %zero = arith.constant 0 : i64
    %one = arith.constant 1 : i64
    %four = arith.constant 4 : i64
    %byte = arith.constant 0 : i8
    %object = llvm.alloca %count x !llvm.struct<(i32, i32)> : (i32) -> !llvm.ptr
    %field = llvm.getelementptr inbounds %object[0, 1]
        : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32)>
    scf.for %iv = %zero to %four step %one : i64 {
      %address = llvm.getelementptr inbounds %field[%iv]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %byte, %address : i8, !llvm.ptr
    }
    dataflow.graph.return %start : none
  }

  dataflow.graph private @bounded_branch_offsets(
      %start: none, %cond: i1, %offset: i64) -> ()
      attributes {input_segments = array<i32: 2, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %count = arith.constant 1 : i32
    %byte = arith.constant 0 : i8
    %object = llvm.alloca %count x !llvm.struct<(i32, i32)> : (i32) -> !llvm.ptr
    %field = llvm.getelementptr inbounds %object[0, 1]
        : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32)>
    scf.if %cond {
      %address = llvm.getelementptr inbounds %field[%offset]
          : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %byte, %address : i8, !llvm.ptr
    } else {
      llvm.store %byte, %field : i8, !llvm.ptr
    }
    dataflow.graph.return %start : none
  }
}

// ESCAPE: local aggregate alloca must be nonescaping and allocated at graph entry

//--- escape.mlir
module attributes {
  llvm.data_layout = "e-p:64:64",
  dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<index, 64>>
} {
  dataflow.graph private @escape(%start: none, %out: !llvm.ptr) -> ()
      attributes {input_segments = array<i32: 1, 0, 0>,
                  result_segments = array<i32: 0, 0, 0>} {
    %one = arith.constant 1 : i32
    %object = llvm.alloca %one x !llvm.struct<(i8, i32)> : (i32) -> !llvm.ptr
    llvm.store %object, %out : !llvm.ptr, !llvm.ptr
    dataflow.graph.return %start : none
  }
}
