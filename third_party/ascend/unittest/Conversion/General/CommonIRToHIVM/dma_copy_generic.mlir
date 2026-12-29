// RUN: triton-opt %s | FileCheck %s

func.func @generic_legacy_copy(%src: tensor<16x!tt.ptr<f32>>, %shared: !tile.buf<[16], f32, shared>) {
  "tile.copy"(%src, %shared) : (tensor<16x!tt.ptr<f32>>, !tile.buf<[16], f32, shared>) -> ()
  return
}
// CHECK-LABEL: func.func @generic_legacy_copy
// CHECK: tile.copy %arg0 -> %arg1 : tensor<16x!tt.ptr<f32>>, !tile.buf<[16], f32, shared>

func.func @generic_local_copy(%shared: !tile.buf<[16], f32, shared>, %local: !tile.buf<[16], f32, local>) {
  tile.copy %shared -> %local : !tile.buf<[16], f32, shared>, !tile.buf<[16], f32, local>
  return
}
// CHECK-LABEL: func.func @generic_local_copy
// CHECK: tile.copy %arg0 -> %arg1
