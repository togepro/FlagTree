// RUN: triton-opt --split-input-file --commonir-to-hivm %s | FileCheck %s

func.func @gm_ub(%view: !tv.tensor_view<64xf32, strides=[1]>, %b: !tile.buf<[64], f32, ub>) {
  tile.copy %view -> %b {cache_policy = 2 : i64} : !tv.tensor_view<64xf32, strides=[1]>, !tile.buf<[64], f32, ub>
  return
}
// CHECK-LABEL: func.func @gm_ub
// CHECK: hivm.hir.load
// CHECK-SAME: eviction_policy = <EvictLast>

// -----

func.func @ub_gm(%a: !tile.buf<[64], f32, ub>, %view: !tv.tensor_view<64xf32, strides=[1]>) {
  tile.copy %a -> %view {atomic = 2 : i64} : !tile.buf<[64], f32, ub>, !tv.tensor_view<64xf32, strides=[1]>
  return
}
// CHECK-LABEL: func.func @ub_gm
// CHECK: hivm.hir.store
// CHECK-SAME: atomic = <max>

// -----

func.func @gm_l1_nd2nz(%view: !tv.tensor_view<16x32xf16, strides=[32, 1]>, %l1: !tile.buf<[16, 32], f16, l1>) {
  tile.copy %view -> %l1 {cache_policy = 3 : i64} : !tv.tensor_view<16x32xf16, strides=[32, 1]>, !tile.buf<[16, 32], f16, l1>
  return
}
// CHECK-LABEL: func.func @gm_l1_nd2nz
// CHECK: hivm.hir.nd2nz
// CHECK-SAME: l2_cache_mode = 4 : i32

// -----

func.func @gm_l1_scale(%view: !tv.tensor_view<32x8xi8, strides=[8, 1]>, %l1: !tile.buf<[2, 2, 16, 2], i8, l1>) {
  tile.copy %view -> %l1 {mx_scale = unit} : !tv.tensor_view<32x8xi8, strides=[8, 1]>, !tile.buf<[2, 2, 16, 2], i8, l1>
  return
}
// CHECK-LABEL: func.func @gm_l1_scale
// CHECK: hivm.hir.load_scale

// -----

func.func @ub_l1(%a: !tile.buf<[64], f32, ub>, %b: !tile.buf<[64], f32, l1>) {
  tile.copy %a -> %b : !tile.buf<[64], f32, ub>, !tile.buf<[64], f32, l1>
  return
}
// CHECK-LABEL: func.func @ub_l1
// CHECK: hivm.hir.copy

// -----

func.func @l1_ub(%a: !tile.buf<[16, 32], f16, l1>, %b: !tile.buf<[16, 32], f16, ub>) {
  tile.copy %a -> %b : !tile.buf<[16, 32], f16, l1>, !tile.buf<[16, 32], f16, ub>
  return
}
// CHECK-LABEL: func.func @l1_ub
// CHECK: hivm.hir.l12ub

// -----

func.func @l1_l0a(%a: !tile.buf<[16, 64], f16, l1>, %b: !tile.buf<[16, 16], f16, l0a>) {
  tile.copy %a -> %b {transpose} : !tile.buf<[16, 64], f16, l1>, !tile.buf<[16, 16], f16, l0a>
  return
}
// CHECK-LABEL: func.func @l1_l0a
// CHECK: hivm.hir.l12l0
// CHECK-SAME: is_transposed = true

// -----

func.func @l1_l0b(%a: !tile.buf<[64, 16], f16, l1>, %b: !tile.buf<[16, 16], f16, l0b>) {
  tile.copy %a -> %b : !tile.buf<[64, 16], f16, l1>, !tile.buf<[16, 16], f16, l0b>
  return
}
// CHECK-LABEL: func.func @l1_l0b
// CHECK: hivm.hir.l12l0
// CHECK-SAME: address_space<cb>

// -----

func.func @l1_bt(%a: !tile.buf<[64], f16, l1>, %b: !tile.buf<[64], f32, bt>) {
  tile.copy %a -> %b {bias_len = 32 : i64} : !tile.buf<[64], f16, l1>, !tile.buf<[64], f32, bt>
  return
}
// CHECK-LABEL: func.func @l1_bt
// CHECK: arith.constant 32 : index
// CHECK: hivm.hir.l12bt
// CHECK-SAME: address_space<biasbuf>

// -----

func.func @l0c_ub_fixpipe(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>, %q: f32) {
  tile.copy %a -> %b quant_scale(%q : f32) {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = qf322f16_pre, relu = relu, ub_split = single, ub_sub_block = sub1>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}
// CHECK-LABEL: func.func @l0c_ub_fixpipe
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: dma_mode = #hivm.dma_mode<nz2nd>
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// CHECK-SAME: pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>
// CHECK-SAME: sub_block_idx = #hivm.fixpipe_sub_block<sub_block_1>
// CHECK-SAME: quant_scale = %{{.*}} : f32

// -----

func.func @l0c_ub_dual(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>) {
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = f322f16, ub_split = row_split>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}
// CHECK-LABEL: func.func @l0c_ub_dual
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: dual_dst_mode = <ROW_SPLIT>
// CHECK-NOT: sub_block_idx

// -----

func.func @l0c_gm(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %dst: !tv.tensor_view<16x32xf16, strides=[32, 1]>) {
  tile.copy %a -> %dst {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = f322f16>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tv.tensor_view<16x32xf16, strides=[32, 1]>
  return
}
// CHECK-LABEL: func.func @l0c_gm
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: dma_mode = #hivm.dma_mode<nz2nd>

// -----

func.func @l0c_l1(%a: !tile.buf<[1, 1, 16, 16], f32, l0c>, %b: !tile.buf<[1, 1, 16, 16], f32, l1>) {
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nz, pre_quant = no_quant, split_channels = true, pad_c0 = false>}
    : !tile.buf<[1, 1, 16, 16], f32, l0c>, !tile.buf<[1, 1, 16, 16], f32, l1>
  return
}
// CHECK-LABEL: func.func @l0c_l1
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: c0_pad_en = false
// CHECK-SAME: channel_split = true


// -----

func.func @l0c_ub_quant_scale_derived_without_fixpipe(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>, %q: f32) {
  tile.copy %a -> %b quant_scale(%q : f32)
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}
// CHECK-LABEL: func.func @l0c_ub_quant_scale_derived_without_fixpipe
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// CHECK-SAME: quant_scale = %{{.*}} : f32

// -----

func.func @gm_l1_nd2nz_rank4_f32(%v: !tv.tensor_view<16x32xf32, strides=[32, 1]>, %l1: !tile.buf<[2, 2, 16, 8], f32, l1>) {
  tile.copy %v -> %l1 : !tv.tensor_view<16x32xf32, strides=[32, 1]>, !tile.buf<[2, 2, 16, 8], f32, l1>
  return
}
// CHECK-LABEL: func.func @gm_l1_nd2nz_rank4_f32
// CHECK: hivm.hir.nd2nz
