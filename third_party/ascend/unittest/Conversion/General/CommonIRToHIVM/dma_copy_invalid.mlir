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


// -----

func.func @invalid_cache_policy_attr(%v: !tv.tensor_view<64xf32, strides=[1]>, %b: !tile.buf<[64], f32, ub>) {
  // expected-error@+1 {{Invalid attribute `cache_policy` in property conversion}}
  tile.copy %v -> %b {cache_policy = 5 : i64} : !tv.tensor_view<64xf32, strides=[1]>, !tile.buf<[64], f32, ub>
  return
}

// -----

func.func @invalid_transpose_attr(%v: !tv.tensor_view<64xf32, strides=[1]>, %b: !tile.buf<[64], f32, ub>) {
  // expected-error@+1 {{Invalid attribute `transpose` in property conversion}}
  tile.copy %v -> %b {transpose = true} : !tv.tensor_view<64xf32, strides=[1]>, !tile.buf<[64], f32, ub>
  return
}

// -----

func.func @duplicate_fixpipe_param(%a: !tile.buf<[1, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>) {
  // expected-error@+1 {{duplicate fixpipe parameter 'dma_mode'}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, dma_mode = nz2nz>}
    : !tile.buf<[1, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}

// -----

func.func @encoded_source_view(%v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, %b: !tile.buf<[16], f32, ub>) {
  // expected-error@+1 {{DMA copy source tensor_view must be a base unencoded view}}
  tile.copy %v -> %b : !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, !tile.buf<[16], f32, ub>
  return
}

// -----

func.func @encoded_destination_view(%a: !tile.buf<[16], f32, ub>, %v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>) {
  // expected-error@+1 {{DMA copy destination tensor_view must be a base unencoded view}}
  tile.copy %a -> %v : !tile.buf<[16], f32, ub>, !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>
  return
}

// -----

func.func @gm_ub_shape_mismatch(%v: !tv.tensor_view<128xf32, strides=[1]>, %b: !tile.buf<[64], f32, ub>) {
  // expected-error@+1 {{source and destination shapes must match for gm -> ub}}
  tile.copy %v -> %b : !tv.tensor_view<128xf32, strides=[1]>, !tile.buf<[64], f32, ub>
  return
}

// -----

func.func @l1_l0_rank_contract(%a: !tile.buf<[64], f16, l1>, %b: !tile.buf<[16], f16, l0a>) {
  // expected-error@+1 {{L1->L0A/B requires static positive rank-2 or rank-4 source and destination shapes}}
  tile.copy %a -> %b : !tile.buf<[64], f16, l1>, !tile.buf<[16], f16, l0a>
  return
}

// -----

func.func @l1_bt_dtype_contract(%a: !tile.buf<[64], i32, l1>, %b: !tile.buf<[64], f32, bt>) {
  // expected-error@+1 {{L1->BT requires f16/bf16/f32->f32 or i32->i32 element types}}
  tile.copy %a -> %b {bias_len = 32 : i64} : !tile.buf<[64], i32, l1>, !tile.buf<[64], f32, bt>
  return
}

// -----

func.func @l0c_fixpipe_bad_dtype(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], i32, ub>) {
  // expected-error@+1 {{unsupported fixpipe source/destination dtype pair}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], i32, ub>
  return
}

// -----

func.func @l0c_fixpipe_pre_quant_mismatch(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f32, ub>) {
  // expected-error@+1 {{fixpipe pre_quant mode is incompatible with source and destination element types}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = qf322f16_pre>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f32, ub>
  return
}

// -----

func.func @l0c_fixpipe_qf_without_scale(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>) {
  // expected-error@+1 {{QF* pre_quant modes require a quant_scale operand}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = qf322f16_pre>}
    : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}

// -----

func.func @l0c_fixpipe_square_ambiguous(%a: !tile.buf<[1, 1, 16, 16], f32, l0c>, %b: !tile.buf<[16, 16], f16, ub>) {
  // expected-error@+1 {{square rank-2 fixpipe destination is ambiguous between NZ2ND and NZ2DN}}
  tile.copy %a -> %b : !tile.buf<[1, 1, 16, 16], f32, l0c>, !tile.buf<[16, 16], f16, ub>
  return
}

// -----

func.func @l0c_fixpipe_shape_mismatch(%a: !tile.buf<[1, 1, 16, 16], f32, l0c>, %b: !tile.buf<[8, 32], f16, ub>) {
  // expected-error@+1 {{cannot derive fixpipe dma_mode: destination shape matches neither the source logical [M,N] nor non-square [N,M]}}
  tile.copy %a -> %b : !tile.buf<[1, 1, 16, 16], f32, l0c>, !tile.buf<[8, 32], f16, ub>
  return
}

// -----

func.func @gm_l1_mx_scale_bad_dtype(%v: !tv.tensor_view<32x8xf32, strides=[8, 1]>, %l1: !tile.buf<[2, 2, 16, 2], f32, l1>) {
  // expected-error@+1 {{mx_scale requires int8 or uint8 source and destination element types}}
  tile.copy %v -> %l1 {mx_scale = unit} : !tv.tensor_view<32x8xf32, strides=[8, 1]>, !tile.buf<[2, 2, 16, 2], f32, l1>
  return
}

// -----

func.func @gm_l1_mx_scale_bad_shape(%v: !tv.tensor_view<32x8xi8, strides=[8, 1]>, %l1: !tile.buf<[2, 2, 16, 4], i8, l1>) {
  // expected-error@+1 {{mx_scale destination fractal shape must end in 16x2}}
  tile.copy %v -> %l1 {mx_scale = unit} : !tv.tensor_view<32x8xi8, strides=[8, 1]>, !tile.buf<[2, 2, 16, 4], i8, l1>
  return
}


// -----

func.func @l1_l0_rank3_contract(%a: !tile.buf<[1, 16, 16], f16, l1>, %b: !tile.buf<[16, 16], f16, l0a>) {
  // expected-error@+1 {{L1->L0A/B requires static positive rank-2 or rank-4 source and destination shapes}}
  tile.copy %a -> %b : !tile.buf<[1, 16, 16], f16, l1>, !tile.buf<[16, 16], f16, l0a>
  return
}


// -----

func.func @quant_scale_non_f32(%a: !tile.buf<[64], f32, ub>, %b: tensor<64x!tt.ptr<f32>>, %m: tensor<64xi1>) {
  // expected-error@+1 {{quant_scale operand must have f32 type}}
  tile.copy %a -> %b quant_scale(%m : tensor<64xi1>) : !tile.buf<[64], f32, ub>, tensor<64x!tt.ptr<f32>>
  return
}

// -----

func.func @mixed_shared_ub_copy(%a: !tile.buf<[64], f32, shared>, %b: !tile.buf<[64], f32, ub>) {
  // expected-error@+1 {{unsupported mixed, same-space, or non-on-chip buffer copy endpoints}}
  tile.copy %a -> %b : !tile.buf<[64], f32, shared>, !tile.buf<[64], f32, ub>
  return
}

// -----

func.func @same_space_shared_copy(%a: !tile.buf<[64], f32, shared>, %b: !tile.buf<[64], f32, shared>) {
  // expected-error@+1 {{unsupported mixed, same-space, or non-on-chip buffer copy endpoints}}
  tile.copy %a -> %b : !tile.buf<[64], f32, shared>, !tile.buf<[64], f32, shared>
  return
}

// -----

func.func @l0c_malformed_explicit_mode(%a: !tile.buf<[2, 1, 16, 8], f32, l0c>, %b: !tile.buf<[16, 32], f16, ub>) {
  // expected-error@+1 {{L0C fixpipe source must have a static positive rank-2 shape or a rank-4 fractal shape ending in 16x16}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd>}
    : !tile.buf<[2, 1, 16, 8], f32, l0c>, !tile.buf<[16, 32], f16, ub>
  return
}

// -----

func.func @ub_ub_shape_mismatch(%a: !tile.buf<[64], f32, ub>, %b: !tile.buf<[128], f32, ub>) {
  // expected-error@+1 {{source and destination shapes must match for ub -> ub}}
  tile.copy %a -> %b : !tile.buf<[64], f32, ub>, !tile.buf<[128], f32, ub>
  return
}

// -----

func.func @gm_l1_nd2nz_bad_c0(%v: !tv.tensor_view<16x32xf32, strides=[32, 1]>, %l1: !tile.buf<[2, 2, 16, 4], f32, l1>) {
  // expected-error@+1 {{GM->L1 nd2nz requires a matching rank-2 logical destination or a rank-4 fractal destination with inner shape 16xC0 for the element type}}
  tile.copy %v -> %l1 : !tv.tensor_view<16x32xf32, strides=[32, 1]>, !tile.buf<[2, 2, 16, 4], f32, l1>
  return
}


// -----

func.func @negative_tensor_view_size(%src: !tt.ptr<f32>) {
  %cneg_i64 = arith.constant -4 : i64
  %cneg = arith.index_cast %cneg_i64 : i64 to index
  %c1_i64 = arith.constant 1 : i64
  %c1 = arith.index_cast %c1_i64 : i64 to index
  // expected-error@+1 {{tensor_view shape dimensions must be positive, got -4}}
  %base = tv.make_tensor_view %src, sizes = [%cneg], strides = [%c1] : !tt.ptr<f32> -> !tv.tensor_view<?xf32, strides=[?]>
  tt.return
}

// -----

func.func @zero_tensor_view_size(%src: !tt.ptr<f32>) {
  %c0_i64 = arith.constant 0 : i64
  %c0 = arith.index_cast %c0_i64 : i64 to index
  %c1_i64 = arith.constant 1 : i64
  %c1 = arith.index_cast %c1_i64 : i64 to index
  // expected-error@+1 {{tensor_view shape dimensions must be positive, got 0}}
  %base = tv.make_tensor_view %src, sizes = [%c0], strides = [%c1] : !tt.ptr<f32> -> !tv.tensor_view<?xf32, strides=[?]>
  tt.return
}


// -----

func.func @mixed_pointer_to_view(%p: !tt.ptr<f32>, %v: !tv.tensor_view<64xf32, strides=[1]>) {
  // expected-error@+1 {{tile.copy cannot mix a tensor_view endpoint with a legacy pointer/pointer-tensor endpoint}}
  tile.copy %p -> %v : !tt.ptr<f32>, !tv.tensor_view<64xf32, strides=[1]>
  return
}

// -----

func.func @mixed_view_to_pointer(%v: !tv.tensor_view<64xf32, strides=[1]>, %p: !tt.ptr<f32>) {
  // expected-error@+1 {{tile.copy cannot mix a tensor_view endpoint with a legacy pointer/pointer-tensor endpoint}}
  tile.copy %v -> %p : !tv.tensor_view<64xf32, strides=[1]>, !tt.ptr<f32>
  return
}

// -----

func.func @l1_l0_not_multiple_16(%a: !tile.buf<[16, 8], f16, l1>, %b: !tile.buf<[16, 8], f16, l0a>) {
  // expected-error@+1 {{L1->L0A/B K and M/N must be multiples of 16}}
  tile.copy %a -> %b : !tile.buf<[16, 8], f16, l1>, !tile.buf<[16, 8], f16, l0a>
  return
}

// -----

func.func @l1_l0_bad_inner_c0(%a: !tile.buf<[4, 4, 16, 4], f16, l1>, %b: !tile.buf<[4, 4, 16, 4], f16, l0a>) {
  // expected-error@+1 {{L1->L0A/B requires static positive rank-2 or rank-4 source and destination shapes with (16, C0) inner dimensions for rank-4 views}}
  tile.copy %a -> %b : !tile.buf<[4, 4, 16, 4], f16, l1>, !tile.buf<[4, 4, 16, 4], f16, l0a>
  return
}

// -----

func.func @l0c_ub_nz2nz_bad_block_stride(%a: !tile.buf<[1, 1, 16, 16], f32, l0c>, %b: !tile.buf<[1, 300, 16, 16], f16, ub>) {
  // expected-error@+1 {{NZ2NZ UB destination block stride exceeds 65535 elements}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nz, pre_quant = f322f16>}
    : !tile.buf<[1, 1, 16, 16], f32, l0c>, !tile.buf<[1, 300, 16, 16], f16, ub>
  return
}

// -----

func.func @gm_ub_column_major(%v: !tv.tensor_view<16x32xf32, strides=[1, 16]>, %b: !tile.buf<[16, 32], f32, ub>) {
  // expected-error@+1 {{GM->UB requires a contiguous last dimension (stride 1) on the GM tensor_view, got stride 16}}
  tile.copy %v -> %b : !tv.tensor_view<16x32xf32, strides=[1, 16]>, !tile.buf<[16, 32], f32, ub>
  return
}

// -----

func.func @gm_l1_column_major(%v: !tv.tensor_view<16x32xf16, strides=[1, 16]>, %b: !tile.buf<[16, 32], f16, l1>) {
  // expected-error@+1 {{GM->L1 requires a contiguous last dimension (stride 1) on the GM tensor_view, got stride 16}}
  tile.copy %v -> %b : !tv.tensor_view<16x32xf16, strides=[1, 16]>, !tile.buf<[16, 32], f16, l1>
  return
}


// -----

func.func @gm_ub_make_tensor_view_column_major(%src: !tt.ptr<f32>, %b: !tile.buf<[16, 32], f32, ub>) {
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %s1 = arith.constant 1 : index
  %s16 = arith.constant 16 : index
  %base = tv.make_tensor_view %src, sizes = [%c16, %c32], strides = [%s1, %s16] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  // expected-error@+1 {{GM->UB requires a contiguous last dimension (stride 1) on the GM tensor_view, got stride 16}}
  tile.copy %base -> %b : !tv.tensor_view<?x?xf32, strides=[?, ?]>, !tile.buf<[16, 32], f32, ub>
  return
}


// -----

func.func @tile_store_bad_value_shape(%v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, %value: tensor<32xf32>, %c0: index) {
  // expected-error@+1 {{tile.store TensorView source shape must match the view tile shape}}
  tile.store %value -> %v [%c0] : tensor<32xf32>, !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, index
  return
}

// -----

func.func @tile_load_bad_index_count(%v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, %c0: index) {
  // expected-error@+1 {{tile.load expects 1 TensorView indices but got 2}}
  %value = tile.load %v [%c0, %c0] : !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, index, index -> tensor<16xf32>
  return
}

// -----

func.func @tile_load_bad_result_shape(%v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, %c0: index) {
  // expected-error@+1 {{tile.load TensorView result shape must match the view tile shape}}
  %value = tile.load %v [%c0] : !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, index -> tensor<32xf32>
  return
}
// -----

func.func @make_tensor_view_static_metadata_mismatch(%src: !tt.ptr<f32>, %b: !tile.buf<[16, 32], f32, ub>) {
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %s1 = arith.constant 1 : index
  %s16 = arith.constant 16 : index
  // expected-error@+1 {{result type stride #0 (32) does not match stride operand (1)}}
  %v = tv.make_tensor_view %src, sizes = [%c16, %c32], strides = [%s1, %s16] : !tt.ptr<f32> -> !tv.tensor_view<16x32xf32, strides=[32, 1]>
  tile.copy %v -> %b : !tv.tensor_view<16x32xf32, strides=[32, 1]>, !tile.buf<[16, 32], f32, ub>
  return
}

// -----

func.func @partition_dim_map_duplicate(%src: !tt.ptr<f32>) {
  %c16 = arith.constant 16 : index
  %c1 = arith.constant 1 : index
  %base = tv.make_tensor_view %src, sizes = [%c16, %c16], strides = [%c16, %c1] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  // expected-error@+1 {{dim_map has duplicate entry 0}}
  %view = tv.make_partition_view %base : !tv.tensor_view<?x?xf32, strides=[?, ?]> -> !tv.tensor_view<?x?xf32, strides=[?, ?], #tv.partition_view<tile = [16, 16], dim_map = [0, 0], padding_value = zero>>
  return
}


// -----

func.func @l1_l0_rank4_mul_overflow(%a: !tile.buf<[2305843009213693952, 16, 16, 16], f16, l1>, %b: !tile.buf<[2305843009213693952, 16, 16, 16], f16, l0a>) {
  // expected-error@+1 {{L1->L0A/B K and M/N extents overflow int64_t}}
  tile.copy %a -> %b : !tile.buf<[2305843009213693952, 16, 16, 16], f16, l1>, !tile.buf<[2305843009213693952, 16, 16, 16], f16, l0a>
  return
}

// -----

func.func @gm_l1_view_size_mismatch(%src: !tt.ptr<f32>, %l1: !tile.buf<[16, 32], f32, l1>) {
  %c128 = arith.constant 128 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %v = tv.make_tensor_view %src, sizes = [%c128, %c32], strides = [%c32, %c1] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  // expected-error@+1 {{GM->L1 nd2nz requires a matching rank-2 logical destination or a rank-4 fractal destination with inner shape 16xC0 for the element type}}
  tile.copy %v -> %l1 : !tv.tensor_view<?x?xf32, strides=[?, ?]>, !tile.buf<[16, 32], f32, l1>
  return
}

// -----

func.func @l0c_gm_view_size_mismatch(%a: !tile.buf<[2, 1, 16, 16], f32, l0c>, %dst: !tt.ptr<f32>) {
  %c8 = arith.constant 8 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %v = tv.make_tensor_view %dst, sizes = [%c8, %c32], strides = [%c32, %c1] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  // expected-error@+1 {{fixpipe dma_mode destination shape does not match its rank-2 layout}}
  tile.copy %a -> %v {fixpipe = #tile.fixpipe<dma_mode = nz2nd>} : !tile.buf<[2, 1, 16, 16], f32, l0c>, !tv.tensor_view<?x?xf32, strides=[?, ?]>
  return
}

// -----

func.func @i32_ui8_no_quant(%a: !tile.buf<[2, 1, 16, 16], i32, l0c>, %b: !tile.buf<[16, 32], ui8, ub>) {
  // expected-error@+1 {{fixpipe pre_quant mode is incompatible with source and destination element types}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd, pre_quant = no_quant>} : !tile.buf<[2, 1, 16, 16], i32, l0c>, !tile.buf<[16, 32], ui8, ub>
  return
}


// -----

func.func @l0c_fixpipe_explicit_overflow(%a: !tile.buf<[1152921504606846976, 16, 16, 16], f32, l0c>, %b: !tile.buf<[256, 32], f16, ub>) {
  // expected-error@+1 {{cannot validate fixpipe dma_mode because the L0C source logical shape is unavailable or overflows int64_t}}
  tile.copy %a -> %b {fixpipe = #tile.fixpipe<dma_mode = nz2nd>}
    : !tile.buf<[1152921504606846976, 16, 16, 16], f32, l0c>, !tile.buf<[256, 32], f16, ub>
  return
}
