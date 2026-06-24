@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Gaussian_blurParams {
  width: u32,
  height: u32,
}
@group(0) @binding(2) var<uniform> wp_params: Gaussian_blurParams;

@compute @workgroup_size(64, 1, 1)
fn gaussian_blur(
  @builtin(global_invocation_id) wp_gid: vec3<u32>
) {
  let x = i32(wp_gid.x);
  let y = i32(wp_gid.y);
  if ((x < i32(wp_params.width)) && (y < i32(wp_params.height))) {
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy += 1) {
      for (var dx = -1; dx <= 1; dx += 1) {
        let nx = clamp(x + dx, 0, i32(wp_params.width) - 1);
        let ny = clamp(y + dy, 0, i32(wp_params.height) - 1);
        var weight = 1.0;
        if ((dx == 0) && (dy == 0)) {
          weight = 4.0;
        } else {
          if ((dx == 0) || (dy == 0)) {
            weight = 2.0;
          }
        }
        sum += input[(u32(ny) * wp_params.width) + u32(nx)] * weight;
      }
    }
    output[(u32(y) * wp_params.width) + u32(x)] = sum / 16.0;
  }
}
