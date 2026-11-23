#version 330 core
in vec2 v_uv;

uniform samplerCube u_cubemap;
uniform sampler2D u_ray_lut;   // RGBA16F: rgb = local_ray, a >= 0 vignette, a <= -1 barrel mask
uniform mat3 u_cam_rot;        // camera local (+Z forward, +X right, +Y up) -> world

out vec4 f_color;

void main() {
    vec4 lut = texture(u_ray_lut, v_uv);
    if (lut.a < 0.0) {
        float mask = clamp(-lut.a - 1.0, 0.0, 1.0);
        f_color = vec4(vec3(0.025) * mask, 1.0);
        return;
    }
    vec3 world_ray = normalize(u_cam_rot * lut.rgb);
    vec3 col = texture(u_cubemap, world_ray).rgb;
    f_color = vec4(col * lut.a, 1.0);
}
