// RUN: triton-opt --split-input-file --verify-diagnostics %s

func.func @cache_on_bad_route(%a: !tile.buf<[64], f32, ub>, %b: !tile.buf<[64], f32, l1>) {
  // expected-error@+1 {{cache_policy applies only to GM->UB and GM->L1 nd2nz routes}}
  tile.copy %a -> %b {cache_policy = 1 : i64} : !tile.buf<[64], f32, ub>, !tile.buf<[64], f32, l1>
  return
}

// -----

func.func @mx_and_cache_conflict(%v: !tv.tensor_view<64xf32, strides=[1]>, %b: !tile.buf<[64], f32, l1>) {
  // expected-error@+1 {{mx_scale and cache_policy are mutually exclusive on GM->L1}}
  tile.copy %v -> %b {mx_scale = unit, cache_policy = 1 : i64} : !tv.tensor_view<64xf32, strides=[1]>, !tile.buf<[64], f32, l1>
  return
}

// -----

func.func @no_allocate_on_gm_ub(%v: !tv.tensor_view<64xf32, strides=[1]>, %b: !tile.buf<[64], f32, ub>) {
  // expected-error@+1 {{cache_policy=no_allocate is not supported on GM->UB}}
  tile.copy %v -> %b {cache_policy = 3 : i64} : !tv.tensor_view<64xf32, strides=[1]>, !tile.buf<[64], f32, ub>
  return
}

// -----

func.func @transpose_on_bad_route(%a: !tile.buf<[64], f32, ub>, %b: !tile.buf<[64], f32, l1>) {
  // expected-error@+1 {{transpose applies only to L1->L0A/B}}
  tile.copy %a -> %b {transpose} : !tile.buf<[64], f32, ub>, !tile.buf<[64], f32, l1>
  return
}

// -----

func.func @bias_len_missing(%a: !tile.buf<[64], f16, l1>, %b: !tile.buf<[64], f32, bt>) {
  // expected-error@+1 {{L1->BT requires a static bias_len attribute}}
  tile.copy %a -> %b : !tile.buf<[64], f16, l1>, !tile.buf<[64], f32, bt>
  return
}

// -----

func.func @quant_scale_without_qf(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>, %q: f32) {
  // expected-error@+1 {{quant_scale in v1 requires a QF* pre_quant mode}}
  tile.copy %a -> %b quant_scale(%q : f32) {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = f322f16>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}

// -----

func.func @dual_with_subblock(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>) {
  // expected-error@+1 {{ub_sub_block cannot be combined with a split ub_split}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = f322f16, ub_split = row_split, ub_sub_block = sub1>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}

// -----

func.func @split_on_l0c_gm(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %dst: !tv.tensor_view<16x32xf16, strides=[32, 1]>) {
  // expected-error@+1 {{split_channels and pad_c0 apply only to L0C->L1}}
  tile.copy %a -> %dst {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = f322f16, split_channels = true>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tv.tensor_view<16x32xf16, strides=[32, 1]>
  return
}

// -----

func.func @unsupported_route(%a: !tile.buf<[64], f32, ub>, %b: !tile.buf<[64], f32, l0c>) {
  // expected-error@+1 {{unsupported DMA copy route ub -> l0c}}
  tile.copy %a -> %b : !tile.buf<[64], f32, ub>, !tile.buf<[64], f32, l0c>
  return
}
