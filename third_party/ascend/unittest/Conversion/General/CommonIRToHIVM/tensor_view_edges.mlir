// RUN: triton-opt --commonir-tv-ptr-legalize --commonir-to-hivm %s | FileCheck %s

tt.func public @rank2_gather_index_cast_strides(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>, %idx: tensor<4xi32>) {
  %c16 = arith.constant 16 : index
  %c8 = arith.constant 8 : index
  %c8_i64 = arith.constant 8 : i64
  %c1_i64 = arith.constant 1 : i64
  %s8 = arith.index_cast %c8_i64 : i64 to index
  %s1 = arith.index_cast %c1_i64 : i64 to index
  %src_base = tv.make_tensor_view %src, sizes = [%c16, %c8], strides = [%s8, %s1] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  %src_view = tv.make_gather_scatter_view %src_base : !tv.tensor_view<?x?xf32, strides=[?, ?]> -> !tv.tensor_view<?x?xf32, strides=[?, ?], #tv.gather_scatter_view<tile = [4, 8], sparse_dim = [0], padding_value = zero, bounds_check = true>>
  %dst_base = tv.make_tensor_view %dst, sizes = [%c16, %c8], strides = [%s8, %s1] : !tt.ptr<f32> -> !tv.tensor_view<?x?xf32, strides=[?, ?]>
  %dst_view = tv.make_partition_view %dst_base : !tv.tensor_view<?x?xf32, strides=[?, ?]> -> !tv.tensor_view<?x?xf32, strides=[?, ?], #tv.partition_view<tile = [4, 8], dim_map = [0, 1], padding_value = zero>>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %value = tile.load %src_view [%idx, %c1] : !tv.tensor_view<?x?xf32, strides=[?, ?], #tv.gather_scatter_view<tile = [4, 8], sparse_dim = [0], padding_value = zero, bounds_check = true>>, tensor<4xi32>, index -> tensor<4x8xf32>
  tile.store %value -> %dst_view [%c0, %c0] : tensor<4x8xf32>, !tv.tensor_view<?x?xf32, strides=[?, ?], #tv.partition_view<tile = [4, 8], dim_map = [0, 1], padding_value = zero>>, index, index
  tt.return
}
// CHECK-LABEL: tt.func public @rank2_gather_index_cast_strides
// CHECK-NOT: tv.make_tensor_view
// CHECK: hivm.hir.load
// CHECK: scf.if
// CHECK: hivm.hir.store


tt.func public @trunci_constant_stride(%src: !tt.ptr<f32>, %ub: !tile.buf<[16], f32, ub>) {
  %c16 = arith.constant 16 : index
  %c256 = arith.constant 256 : i64
  %trunc = arith.trunci %c256 : i64 to i8
  %stride = arith.index_cast %trunc : i8 to index
  %base = tv.make_tensor_view %src, sizes = [%c16], strides = [%stride] : !tt.ptr<f32> -> !tv.tensor_view<?xf32, strides=[?]>
  tile.copy %base -> %ub : !tv.tensor_view<?xf32, strides=[?]>, !tile.buf<[16], f32, ub>
  tt.return
}
// CHECK-LABEL: tt.func public @trunci_constant_stride
// CHECK: memref.reinterpret_cast %{{.*}} to offset: [%{{.*}}], sizes: [16], strides: [0]
// CHECK: hivm.hir.load
