// RUN: triton-opt --split-input-file --commonir-to-hivm --verify-diagnostics %s

func.func @generic_shared_local_copy(%a: !tile.buf<[16], f32, shared>, %b: !tile.buf<[16], f32, local>) {
  // expected-error@+1 {{failed to lower tile.copy}}
  tile.copy %a -> %b : !tile.buf<[16], f32, shared>, !tile.buf<[16], f32, local>
  return
}

// -----

func.func @generic_store_tensor(%a: !tile.buf<[16], f32, shared>, %v: tensor<16xf32>) {
  // expected-error@+1 {{failed to lower tile.store_tensor with non-on-chip memory space}}
  tile.store_tensor %v -> %a : tensor<16xf32>, !tile.buf<[16], f32, shared>
  return
}

// -----

func.func @generic_subview(%a: !tile.buf<[16], f32, shared>, %c0: index) -> !tile.buf<[8], f32, shared> {
  // expected-error@+1 {{failed to lower tile.subview with non-on-chip memory space}}
  %v = tile.subview %a[%c0] [[8]] [[1]] : !tile.buf<[16], f32, shared> -> !tile.buf<[8], f32, shared>
  return %v : !tile.buf<[8], f32, shared>
}
