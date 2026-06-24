@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct GemmParams {
  M: u32,
  N: u32,
  K: u32,
}
@group(0) @binding(3) var<uniform> wp_params: GemmParams;

@compute @workgroup_size(64, 1, 1)
fn gemm(
  @builtin(global_invocation_id) wp_gid: vec3<u32>
) {
  let gid = wp_gid.x;
  let row = gid / wp_params.N;
  let col = gid % wp_params.N;
  if ((row < wp_params.M) && (col < wp_params.N)) {
    var sum = 0.0;
    for (var k = 0u; k < wp_params.K; k += 1u) {
      sum += A[(row * wp_params.K) + k] * B[(k * wp_params.N) + col];
    }
    C[(row * wp_params.N) + col] = sum;
  }
}
