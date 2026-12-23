// RUN: triton-opt --commonir-to-hivm --verify-diagnostics %s

func.func @residual_view_load(%v: !tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, %c0: index) -> tensor<16xf32> {
  // expected-error@+1 {{failed to lower TensorView tile.load}}
  %0 = "tile.load"(%v, %c0) {dst_space = 1 : i64} : (!tv.tensor_view<64xf32, strides=[1], #tv.partition_view<tile = [16], dim_map = [0], padding_value = zero>>, index) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}
