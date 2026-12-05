// RUN: split-file %s %t
// RUN: not timeout --signal=TERM --kill-after=%loom-timeout-ultrafast %loom-timeout-ultrafast loom-dfg-sim %t/chain.mlir --graph covered_beside_selector_chain --output %t/chain.json 2>&1 | FileCheck %s
// RUN: not timeout --signal=TERM --kill-after=%loom-timeout-ultrafast %loom-timeout-ultrafast loom-dfg-sim %t/ladder.mlir --graph blocked_ladder_beside_direct --output %t/ladder.json 2>&1 | FileCheck %s

// Each graph proves its load covered and then reports its uncovered store.
// The store diagnostic appears only after the load query is decided, and
// only if the load is covered. Validation stops at the first graph error,
// so each graph is its own module.
//
// covered_beside_selector_chain: the load done event reaches the completion
// through one sync, and also feeds a selector chain that never reaches it.
// Deciding coverage must not enumerate the chain's lane product.
//
// blocked_ladder_beside_direct: the first completion is unreachable because
// the lanes of %s0 conflict right after the load, while every later rung
// offers a short route with its own conflict and a longer consistent one.
// The second completion is reached directly. Refuting the first completion
// must not branch over the later rungs.
// CHECK: retirement frontier does not causally cover dataflow.store done

//--- chain.mlir
module {
  dataflow.graph private @covered_beside_selector_chain(
      %start: none,
      %s0: i1, %s1: i1, %s2: i1, %s3: i1,
      %s4: i1, %s5: i1, %s6: i1, %s7: i1,
      %s8: i1, %s9: i1, %s10: i1, %s11: i1,
      %s12: i1, %s13: i1, %s14: i1, %s15: i1,
      %s16: i1, %s17: i1, %s18: i1, %s19: i1,
      %s20: i1, %s21: i1, %s22: i1, %s23: i1,
      %index: index, %memory: memref<2xi32>) -> ()
      attributes {input_segments = array<i32: 25, 0, 1>,
                  result_segments = array<i32: 0, 0, 0>} {
    %value, %loaded = dataflow.load %memory[%index] %start : memref<2xi32>
    %retired = dataflow.sync %loaded : (none) -> none
    %d0:2 = dataflow.demux %s0, %loaded : (i1, none) -> (none, none)
    %m0 = dataflow.mux %s0, %d0#0, %d0#1 : (i1, none, none) -> none
    %d1:2 = dataflow.demux %s1, %m0 : (i1, none) -> (none, none)
    %m1 = dataflow.mux %s1, %d1#0, %d1#1 : (i1, none, none) -> none
    %d2:2 = dataflow.demux %s2, %m1 : (i1, none) -> (none, none)
    %m2 = dataflow.mux %s2, %d2#0, %d2#1 : (i1, none, none) -> none
    %d3:2 = dataflow.demux %s3, %m2 : (i1, none) -> (none, none)
    %m3 = dataflow.mux %s3, %d3#0, %d3#1 : (i1, none, none) -> none
    %d4:2 = dataflow.demux %s4, %m3 : (i1, none) -> (none, none)
    %m4 = dataflow.mux %s4, %d4#0, %d4#1 : (i1, none, none) -> none
    %d5:2 = dataflow.demux %s5, %m4 : (i1, none) -> (none, none)
    %m5 = dataflow.mux %s5, %d5#0, %d5#1 : (i1, none, none) -> none
    %d6:2 = dataflow.demux %s6, %m5 : (i1, none) -> (none, none)
    %m6 = dataflow.mux %s6, %d6#0, %d6#1 : (i1, none, none) -> none
    %d7:2 = dataflow.demux %s7, %m6 : (i1, none) -> (none, none)
    %m7 = dataflow.mux %s7, %d7#0, %d7#1 : (i1, none, none) -> none
    %d8:2 = dataflow.demux %s8, %m7 : (i1, none) -> (none, none)
    %m8 = dataflow.mux %s8, %d8#0, %d8#1 : (i1, none, none) -> none
    %d9:2 = dataflow.demux %s9, %m8 : (i1, none) -> (none, none)
    %m9 = dataflow.mux %s9, %d9#0, %d9#1 : (i1, none, none) -> none
    %d10:2 = dataflow.demux %s10, %m9 : (i1, none) -> (none, none)
    %m10 = dataflow.mux %s10, %d10#0, %d10#1 : (i1, none, none) -> none
    %d11:2 = dataflow.demux %s11, %m10 : (i1, none) -> (none, none)
    %m11 = dataflow.mux %s11, %d11#0, %d11#1 : (i1, none, none) -> none
    %d12:2 = dataflow.demux %s12, %m11 : (i1, none) -> (none, none)
    %m12 = dataflow.mux %s12, %d12#0, %d12#1 : (i1, none, none) -> none
    %d13:2 = dataflow.demux %s13, %m12 : (i1, none) -> (none, none)
    %m13 = dataflow.mux %s13, %d13#0, %d13#1 : (i1, none, none) -> none
    %d14:2 = dataflow.demux %s14, %m13 : (i1, none) -> (none, none)
    %m14 = dataflow.mux %s14, %d14#0, %d14#1 : (i1, none, none) -> none
    %d15:2 = dataflow.demux %s15, %m14 : (i1, none) -> (none, none)
    %m15 = dataflow.mux %s15, %d15#0, %d15#1 : (i1, none, none) -> none
    %d16:2 = dataflow.demux %s16, %m15 : (i1, none) -> (none, none)
    %m16 = dataflow.mux %s16, %d16#0, %d16#1 : (i1, none, none) -> none
    %d17:2 = dataflow.demux %s17, %m16 : (i1, none) -> (none, none)
    %m17 = dataflow.mux %s17, %d17#0, %d17#1 : (i1, none, none) -> none
    %d18:2 = dataflow.demux %s18, %m17 : (i1, none) -> (none, none)
    %m18 = dataflow.mux %s18, %d18#0, %d18#1 : (i1, none, none) -> none
    %d19:2 = dataflow.demux %s19, %m18 : (i1, none) -> (none, none)
    %m19 = dataflow.mux %s19, %d19#0, %d19#1 : (i1, none, none) -> none
    %d20:2 = dataflow.demux %s20, %m19 : (i1, none) -> (none, none)
    %m20 = dataflow.mux %s20, %d20#0, %d20#1 : (i1, none, none) -> none
    %d21:2 = dataflow.demux %s21, %m20 : (i1, none) -> (none, none)
    %m21 = dataflow.mux %s21, %d21#0, %d21#1 : (i1, none, none) -> none
    %d22:2 = dataflow.demux %s22, %m21 : (i1, none) -> (none, none)
    %m22 = dataflow.mux %s22, %d22#0, %d22#1 : (i1, none, none) -> none
    %d23:2 = dataflow.demux %s23, %m22 : (i1, none) -> (none, none)
    %m23 = dataflow.mux %s23, %d23#0, %d23#1 : (i1, none, none) -> none
    %stored = dataflow.store %memory[%index] %value %start : memref<2xi32>

    dataflow.graph.return values() streams() memories()
        complete(%retired : none)
  }
}

//--- ladder.mlir
module {
  dataflow.graph private @blocked_ladder_beside_direct(
      %start: none,
      %s0: i1, %s1: i1, %s2: i1, %s3: i1,
      %s4: i1, %s5: i1, %s6: i1, %s7: i1,
      %s8: i1, %s9: i1, %s10: i1, %s11: i1,
      %s12: i1, %s13: i1, %s14: i1, %s15: i1,
      %s16: i1, %s17: i1, %s18: i1, %s19: i1,
      %s20: i1, %s21: i1, %s22: i1,
      %index: index, %memory: memref<2xi32>) -> ()
      attributes {input_segments = array<i32: 24, 0, 1>,
                  result_segments = array<i32: 0, 0, 0>} {
    %value, %loaded = dataflow.load %memory[%index] %start : memref<2xi32>
    %d0:2 = dataflow.demux %s0, %loaded : (i1, none) -> (none, none)
    %m0 = dataflow.mux %s0, %d0#0, %start : (i1, none, none) -> none
    %r0 = dataflow.mux %s0, %start, %m0 : (i1, none, none) -> none
    %d1:2 = dataflow.demux %s1, %r0 : (i1, none) -> (none, none)
    %m1 = dataflow.mux %s1, %d1#0, %start : (i1, none, none) -> none
    %short1 = dataflow.mux %s1, %start, %m1 : (i1, none, none) -> none
    %l1_0 = dataflow.sync %r0 : (none) -> none
    %l1_1 = dataflow.sync %l1_0 : (none) -> none
    %l1_2 = dataflow.sync %l1_1 : (none) -> none
    %l1_3 = dataflow.sync %l1_2 : (none) -> none
    %r1:2 = dataflow.sync %short1, %l1_3 : (none, none) -> (none, none)
    %d2:2 = dataflow.demux %s2, %r1#0 : (i1, none) -> (none, none)
    %m2 = dataflow.mux %s2, %d2#0, %start : (i1, none, none) -> none
    %short2 = dataflow.mux %s2, %start, %m2 : (i1, none, none) -> none
    %l2_0 = dataflow.sync %r1#0 : (none) -> none
    %l2_1 = dataflow.sync %l2_0 : (none) -> none
    %l2_2 = dataflow.sync %l2_1 : (none) -> none
    %l2_3 = dataflow.sync %l2_2 : (none) -> none
    %r2:2 = dataflow.sync %short2, %l2_3 : (none, none) -> (none, none)
    %d3:2 = dataflow.demux %s3, %r2#0 : (i1, none) -> (none, none)
    %m3 = dataflow.mux %s3, %d3#0, %start : (i1, none, none) -> none
    %short3 = dataflow.mux %s3, %start, %m3 : (i1, none, none) -> none
    %l3_0 = dataflow.sync %r2#0 : (none) -> none
    %l3_1 = dataflow.sync %l3_0 : (none) -> none
    %l3_2 = dataflow.sync %l3_1 : (none) -> none
    %l3_3 = dataflow.sync %l3_2 : (none) -> none
    %r3:2 = dataflow.sync %short3, %l3_3 : (none, none) -> (none, none)
    %d4:2 = dataflow.demux %s4, %r3#0 : (i1, none) -> (none, none)
    %m4 = dataflow.mux %s4, %d4#0, %start : (i1, none, none) -> none
    %short4 = dataflow.mux %s4, %start, %m4 : (i1, none, none) -> none
    %l4_0 = dataflow.sync %r3#0 : (none) -> none
    %l4_1 = dataflow.sync %l4_0 : (none) -> none
    %l4_2 = dataflow.sync %l4_1 : (none) -> none
    %l4_3 = dataflow.sync %l4_2 : (none) -> none
    %r4:2 = dataflow.sync %short4, %l4_3 : (none, none) -> (none, none)
    %d5:2 = dataflow.demux %s5, %r4#0 : (i1, none) -> (none, none)
    %m5 = dataflow.mux %s5, %d5#0, %start : (i1, none, none) -> none
    %short5 = dataflow.mux %s5, %start, %m5 : (i1, none, none) -> none
    %l5_0 = dataflow.sync %r4#0 : (none) -> none
    %l5_1 = dataflow.sync %l5_0 : (none) -> none
    %l5_2 = dataflow.sync %l5_1 : (none) -> none
    %l5_3 = dataflow.sync %l5_2 : (none) -> none
    %r5:2 = dataflow.sync %short5, %l5_3 : (none, none) -> (none, none)
    %d6:2 = dataflow.demux %s6, %r5#0 : (i1, none) -> (none, none)
    %m6 = dataflow.mux %s6, %d6#0, %start : (i1, none, none) -> none
    %short6 = dataflow.mux %s6, %start, %m6 : (i1, none, none) -> none
    %l6_0 = dataflow.sync %r5#0 : (none) -> none
    %l6_1 = dataflow.sync %l6_0 : (none) -> none
    %l6_2 = dataflow.sync %l6_1 : (none) -> none
    %l6_3 = dataflow.sync %l6_2 : (none) -> none
    %r6:2 = dataflow.sync %short6, %l6_3 : (none, none) -> (none, none)
    %d7:2 = dataflow.demux %s7, %r6#0 : (i1, none) -> (none, none)
    %m7 = dataflow.mux %s7, %d7#0, %start : (i1, none, none) -> none
    %short7 = dataflow.mux %s7, %start, %m7 : (i1, none, none) -> none
    %l7_0 = dataflow.sync %r6#0 : (none) -> none
    %l7_1 = dataflow.sync %l7_0 : (none) -> none
    %l7_2 = dataflow.sync %l7_1 : (none) -> none
    %l7_3 = dataflow.sync %l7_2 : (none) -> none
    %r7:2 = dataflow.sync %short7, %l7_3 : (none, none) -> (none, none)
    %d8:2 = dataflow.demux %s8, %r7#0 : (i1, none) -> (none, none)
    %m8 = dataflow.mux %s8, %d8#0, %start : (i1, none, none) -> none
    %short8 = dataflow.mux %s8, %start, %m8 : (i1, none, none) -> none
    %l8_0 = dataflow.sync %r7#0 : (none) -> none
    %l8_1 = dataflow.sync %l8_0 : (none) -> none
    %l8_2 = dataflow.sync %l8_1 : (none) -> none
    %l8_3 = dataflow.sync %l8_2 : (none) -> none
    %r8:2 = dataflow.sync %short8, %l8_3 : (none, none) -> (none, none)
    %d9:2 = dataflow.demux %s9, %r8#0 : (i1, none) -> (none, none)
    %m9 = dataflow.mux %s9, %d9#0, %start : (i1, none, none) -> none
    %short9 = dataflow.mux %s9, %start, %m9 : (i1, none, none) -> none
    %l9_0 = dataflow.sync %r8#0 : (none) -> none
    %l9_1 = dataflow.sync %l9_0 : (none) -> none
    %l9_2 = dataflow.sync %l9_1 : (none) -> none
    %l9_3 = dataflow.sync %l9_2 : (none) -> none
    %r9:2 = dataflow.sync %short9, %l9_3 : (none, none) -> (none, none)
    %d10:2 = dataflow.demux %s10, %r9#0 : (i1, none) -> (none, none)
    %m10 = dataflow.mux %s10, %d10#0, %start : (i1, none, none) -> none
    %short10 = dataflow.mux %s10, %start, %m10 : (i1, none, none) -> none
    %l10_0 = dataflow.sync %r9#0 : (none) -> none
    %l10_1 = dataflow.sync %l10_0 : (none) -> none
    %l10_2 = dataflow.sync %l10_1 : (none) -> none
    %l10_3 = dataflow.sync %l10_2 : (none) -> none
    %r10:2 = dataflow.sync %short10, %l10_3 : (none, none) -> (none, none)
    %d11:2 = dataflow.demux %s11, %r10#0 : (i1, none) -> (none, none)
    %m11 = dataflow.mux %s11, %d11#0, %start : (i1, none, none) -> none
    %short11 = dataflow.mux %s11, %start, %m11 : (i1, none, none) -> none
    %l11_0 = dataflow.sync %r10#0 : (none) -> none
    %l11_1 = dataflow.sync %l11_0 : (none) -> none
    %l11_2 = dataflow.sync %l11_1 : (none) -> none
    %l11_3 = dataflow.sync %l11_2 : (none) -> none
    %r11:2 = dataflow.sync %short11, %l11_3 : (none, none) -> (none, none)
    %d12:2 = dataflow.demux %s12, %r11#0 : (i1, none) -> (none, none)
    %m12 = dataflow.mux %s12, %d12#0, %start : (i1, none, none) -> none
    %short12 = dataflow.mux %s12, %start, %m12 : (i1, none, none) -> none
    %l12_0 = dataflow.sync %r11#0 : (none) -> none
    %l12_1 = dataflow.sync %l12_0 : (none) -> none
    %l12_2 = dataflow.sync %l12_1 : (none) -> none
    %l12_3 = dataflow.sync %l12_2 : (none) -> none
    %r12:2 = dataflow.sync %short12, %l12_3 : (none, none) -> (none, none)
    %d13:2 = dataflow.demux %s13, %r12#0 : (i1, none) -> (none, none)
    %m13 = dataflow.mux %s13, %d13#0, %start : (i1, none, none) -> none
    %short13 = dataflow.mux %s13, %start, %m13 : (i1, none, none) -> none
    %l13_0 = dataflow.sync %r12#0 : (none) -> none
    %l13_1 = dataflow.sync %l13_0 : (none) -> none
    %l13_2 = dataflow.sync %l13_1 : (none) -> none
    %l13_3 = dataflow.sync %l13_2 : (none) -> none
    %r13:2 = dataflow.sync %short13, %l13_3 : (none, none) -> (none, none)
    %d14:2 = dataflow.demux %s14, %r13#0 : (i1, none) -> (none, none)
    %m14 = dataflow.mux %s14, %d14#0, %start : (i1, none, none) -> none
    %short14 = dataflow.mux %s14, %start, %m14 : (i1, none, none) -> none
    %l14_0 = dataflow.sync %r13#0 : (none) -> none
    %l14_1 = dataflow.sync %l14_0 : (none) -> none
    %l14_2 = dataflow.sync %l14_1 : (none) -> none
    %l14_3 = dataflow.sync %l14_2 : (none) -> none
    %r14:2 = dataflow.sync %short14, %l14_3 : (none, none) -> (none, none)
    %d15:2 = dataflow.demux %s15, %r14#0 : (i1, none) -> (none, none)
    %m15 = dataflow.mux %s15, %d15#0, %start : (i1, none, none) -> none
    %short15 = dataflow.mux %s15, %start, %m15 : (i1, none, none) -> none
    %l15_0 = dataflow.sync %r14#0 : (none) -> none
    %l15_1 = dataflow.sync %l15_0 : (none) -> none
    %l15_2 = dataflow.sync %l15_1 : (none) -> none
    %l15_3 = dataflow.sync %l15_2 : (none) -> none
    %r15:2 = dataflow.sync %short15, %l15_3 : (none, none) -> (none, none)
    %d16:2 = dataflow.demux %s16, %r15#0 : (i1, none) -> (none, none)
    %m16 = dataflow.mux %s16, %d16#0, %start : (i1, none, none) -> none
    %short16 = dataflow.mux %s16, %start, %m16 : (i1, none, none) -> none
    %l16_0 = dataflow.sync %r15#0 : (none) -> none
    %l16_1 = dataflow.sync %l16_0 : (none) -> none
    %l16_2 = dataflow.sync %l16_1 : (none) -> none
    %l16_3 = dataflow.sync %l16_2 : (none) -> none
    %r16:2 = dataflow.sync %short16, %l16_3 : (none, none) -> (none, none)
    %d17:2 = dataflow.demux %s17, %r16#0 : (i1, none) -> (none, none)
    %m17 = dataflow.mux %s17, %d17#0, %start : (i1, none, none) -> none
    %short17 = dataflow.mux %s17, %start, %m17 : (i1, none, none) -> none
    %l17_0 = dataflow.sync %r16#0 : (none) -> none
    %l17_1 = dataflow.sync %l17_0 : (none) -> none
    %l17_2 = dataflow.sync %l17_1 : (none) -> none
    %l17_3 = dataflow.sync %l17_2 : (none) -> none
    %r17:2 = dataflow.sync %short17, %l17_3 : (none, none) -> (none, none)
    %d18:2 = dataflow.demux %s18, %r17#0 : (i1, none) -> (none, none)
    %m18 = dataflow.mux %s18, %d18#0, %start : (i1, none, none) -> none
    %short18 = dataflow.mux %s18, %start, %m18 : (i1, none, none) -> none
    %l18_0 = dataflow.sync %r17#0 : (none) -> none
    %l18_1 = dataflow.sync %l18_0 : (none) -> none
    %l18_2 = dataflow.sync %l18_1 : (none) -> none
    %l18_3 = dataflow.sync %l18_2 : (none) -> none
    %r18:2 = dataflow.sync %short18, %l18_3 : (none, none) -> (none, none)
    %d19:2 = dataflow.demux %s19, %r18#0 : (i1, none) -> (none, none)
    %m19 = dataflow.mux %s19, %d19#0, %start : (i1, none, none) -> none
    %short19 = dataflow.mux %s19, %start, %m19 : (i1, none, none) -> none
    %l19_0 = dataflow.sync %r18#0 : (none) -> none
    %l19_1 = dataflow.sync %l19_0 : (none) -> none
    %l19_2 = dataflow.sync %l19_1 : (none) -> none
    %l19_3 = dataflow.sync %l19_2 : (none) -> none
    %r19:2 = dataflow.sync %short19, %l19_3 : (none, none) -> (none, none)
    %d20:2 = dataflow.demux %s20, %r19#0 : (i1, none) -> (none, none)
    %m20 = dataflow.mux %s20, %d20#0, %start : (i1, none, none) -> none
    %short20 = dataflow.mux %s20, %start, %m20 : (i1, none, none) -> none
    %l20_0 = dataflow.sync %r19#0 : (none) -> none
    %l20_1 = dataflow.sync %l20_0 : (none) -> none
    %l20_2 = dataflow.sync %l20_1 : (none) -> none
    %l20_3 = dataflow.sync %l20_2 : (none) -> none
    %r20:2 = dataflow.sync %short20, %l20_3 : (none, none) -> (none, none)
    %d21:2 = dataflow.demux %s21, %r20#0 : (i1, none) -> (none, none)
    %m21 = dataflow.mux %s21, %d21#0, %start : (i1, none, none) -> none
    %short21 = dataflow.mux %s21, %start, %m21 : (i1, none, none) -> none
    %l21_0 = dataflow.sync %r20#0 : (none) -> none
    %l21_1 = dataflow.sync %l21_0 : (none) -> none
    %l21_2 = dataflow.sync %l21_1 : (none) -> none
    %l21_3 = dataflow.sync %l21_2 : (none) -> none
    %r21:2 = dataflow.sync %short21, %l21_3 : (none, none) -> (none, none)
    %d22:2 = dataflow.demux %s22, %r21#0 : (i1, none) -> (none, none)
    %m22 = dataflow.mux %s22, %d22#0, %start : (i1, none, none) -> none
    %short22 = dataflow.mux %s22, %start, %m22 : (i1, none, none) -> none
    %l22_0 = dataflow.sync %r21#0 : (none) -> none
    %l22_1 = dataflow.sync %l22_0 : (none) -> none
    %l22_2 = dataflow.sync %l22_1 : (none) -> none
    %l22_3 = dataflow.sync %l22_2 : (none) -> none
    %r22:2 = dataflow.sync %short22, %l22_3 : (none, none) -> (none, none)
    %direct = dataflow.sync %loaded : (none) -> none
    %stored = dataflow.store %memory[%index] %value %start : memref<2xi32>

    dataflow.graph.return values() streams() memories()
        complete(%r22#0, %direct : none, none)
  }
}
