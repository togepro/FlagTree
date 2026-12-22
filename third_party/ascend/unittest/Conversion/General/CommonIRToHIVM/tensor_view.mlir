// RUN: triton-opt --commonir-tv-ptr-legalize --commonir-to-hivm %s | FileCheck %s

// CHECK-LABEL: tt.func public @partition_kernel(%arg0: memref<?xf32, #hivm.address_space<gm>>, %arg1: memref<?xf32, #hivm.address_space<gm>>)
// CHECK-NOT: tv.make_tensor_view
// CHECK-NOT: tv.make_partition_view
// CHECK-NOT: tile.load
// CHECK-NOT: tile.store
// CHECK: hivm.hir.load
// CHECK: hivm.hir.vbrc
// CHECK: hivm.hir.store
tt.func public @partition_kernel(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
  %c64_i64 = arith.constant 64 : i64
  %c1_i64 = arith.constant 1 : i64
  %c64 = arith.index_cast %c64_i64 : i64 to index
  %c1 = arith.index_cast %c1_i64 : i64 to index
  %src_base = tv.make_tensor_view %src, sizes = [%c64], strides = [%c1] : !tt.ptr<f32> -> !tv.tensor_view<?xf32, strides=[?]>
  %src_view = tv.make_partition_view %src_base : !tv.tensor_view<?xf32, strides=[?]> -> !tv.tensor_view<?xf32, strides=[?], #tv.partition_view<tile = [16], dim_map = [0], padding_value = -inf>>
  %dst_base = tv.make_tensor_view %dst, sizes = [%c64], strides = [%c1] : !tt.ptr<f32> -> !tv.tensor_view<?xf32, strides=[?]>
  %dst_view = tv.make_partition_view %dst_base : !tv.tensor_view<?xf32, strides=[?]> -> !tv.tensor_view<?xf32, strides=[?], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.index_cast %c0_i32 : i32 to index
  %value = tile.load %src_view [%c0] : !tv.tensor_view<?xf32, strides=[?], #tv.partition_view<tile = [16], dim_map = [0], padding_value = -inf>>, index -> tensor<16xf32>
  tile.store %value -> %dst_view [%c0] : tensor<16xf32>, !tv.tensor_view<?xf32, strides=[?], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, index
  tt.return
} loc(#loc)
#loc = loc("tensor_view.mlir":1:1)
