// RUN: split-file %s %t
// RUN: loom-raise-opt --loom-raise-pipeline %t/source-marker.mlir | FileCheck %s --check-prefix=SOURCE --implicit-check-not=loom.lifted_placeholder
// RUN: loom-raise-opt --loom-raise-pipeline %t/signed-carry.mlir | FileCheck %s --check-prefix=SIGNED --implicit-check-not=loom.lifted_placeholder
// RUN: not loom-raise-opt --loom-define-lifted-placeholders %t/source-marker.mlir 2>&1 | FileCheck %s --check-prefix=STANDALONE
// RUN: not loom-raise-opt --pass-pipeline='builtin.module(loom-define-lifted-placeholders)' %t/source-marker.mlir 2>&1 | FileCheck %s --check-prefix=TEXTUAL

// The definition runs only inside the raising pipeline, after the lift has
// removed every marker its input spelled. No driver entry point reaches it
// directly, so a forged marker cannot select a value for replacement.
// STANDALONE: Unknown command line argument '--loom-define-lifted-placeholders'
// TEXTUAL: 'loom-define-lifted-placeholders' does not refer to a registered pass

// The lift alone gives a placeholder its marker. A marker the input already
// spells has no lift provenance, so neither a defined source value nor a
// source undef carrying it is replaced.
// SOURCE-LABEL: func.func @source_defined
// SOURCE: %[[SUM:.*]] = arith.addi %arg0, %arg0 : i32
// SOURCE: return %[[SUM]] : i32
// SOURCE-LABEL: llvm.func @source_undef
// SOURCE: %[[UNDEF:.*]] = llvm.mlir.undef : i32
// SOURCE: arith.select %arg0, %[[UNDEF]], %arg1 : i32

// A native callable spells its placeholders ub.poison. The signless i32
// discriminator placeholder becomes zero; arith.constant cannot spell a
// signed si32, so that placeholder keeps its exceptional spelling.
// SIGNED-LABEL: func.func @native_irreducible
// SIGNED-NOT: ub.poison : i32
// SIGNED: ub.poison : si32
// SIGNED: scf.while

//--- source-marker.mlir
module {
  func.func @source_defined(%arg: i32) -> i32 {
    %result = arith.addi %arg, %arg {loom.lifted_placeholder} : i32
    return %result : i32
  }
  llvm.func @source_undef(%take_carry: i1, %live: i32) -> i32 {
    %carry = llvm.mlir.undef {loom.lifted_placeholder} : i32
    %result = llvm.select %take_carry, %carry, %live : i1, i32
    llvm.return %result : i32
  }
}

//--- signed-carry.mlir
module {
  func.func @native_irreducible(%entry: i1, %again: i1, %a: si32, %b: si32) -> si32 {
    cf.cond_br %entry, ^left(%a : si32), ^right(%b : si32)
  ^left(%l: si32):
    cf.cond_br %again, ^right(%l : si32), ^exit(%l : si32)
  ^right(%r: si32):
    cf.cond_br %again, ^left(%r : si32), ^exit(%r : si32)
  ^exit(%out: si32):
    return %out : si32
  }
}
