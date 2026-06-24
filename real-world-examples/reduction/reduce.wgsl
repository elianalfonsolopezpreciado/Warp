@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Reduce_stepParams {
  n: u32,
}
@group(0) @binding(2) var<uniform> wp_params: Reduce_stepParams;

@compute @workgroup_size(256, 1, 1)
fn reduce_step(
  @builtin(global_invocation_id) wp_gid: vec3<u32>,
  @builtin(local_invocation_id) wp_lid: vec3<u32>,
  @builtin(workgroup_id) wp_wid: vec3<u32>
) {
  let tid = wp_lid.x;
  let gid = wp_gid.x;
  if (tid == 0u) {
    var sum = 0.0;
    let start = gid;
    let end = min(start + 256u, wp_params.n);
    for (var i = start; i < end; i += 1u) {
      sum += input[i];
    }
    output[wp_wid.x] = sum;
  }
}
