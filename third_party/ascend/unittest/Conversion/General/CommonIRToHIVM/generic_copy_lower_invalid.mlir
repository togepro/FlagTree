// RUN: triton-opt --commonir-to-hivm --verify-diagnostics %s

func.func @generic_shared_local_copy(%a: !tile.buf<[16], f32, shared>, %b: !tile.buf<[16], f32, local>) {
  // expected-error@+1 {{failed to lower tile.copy}}
  tile.copy %a -> %b : !tile.buf<[16], f32, shared>, !tile.buf<[16], f32, local>
  return
}
