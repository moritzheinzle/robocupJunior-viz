#version 330 core
in vec3 v_normal;
uniform vec3 u_emissive_color;
uniform float u_emissive_strength;
uniform int u_hdr_mode;
out vec4 f_color;
void main() {
    // Bottom face (-Y) glows brightly as the softbox diffuser; sides/top are dark housing
    float is_bottom = smoothstep(-0.3, -0.9, v_normal.y);
    vec3 housing = vec3(0.08, 0.085, 0.095);
    if (u_hdr_mode != 0) {
        vec3 glow_hdr = u_emissive_color * (u_emissive_strength * 1.45);
        f_color = vec4(mix(housing, glow_hdr, is_bottom), 1.0);
        return;
    }
    vec3 glow = u_emissive_color * min(u_emissive_strength, 1.6);
    vec3 col = mix(housing, glow, is_bottom);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    f_color = vec4(col, 1.0);
}
