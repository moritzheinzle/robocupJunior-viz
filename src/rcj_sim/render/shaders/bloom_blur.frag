#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel_dir;
out vec4 f_color;

void main() {
    // 9-tap separable Gaussian filter
    const float w0 = 0.2270270270;
    const float w1 = 0.1945945946;
    const float w2 = 0.1216216216;
    const float w3 = 0.0540540541;
    const float w4 = 0.0162162162;

    vec3 acc = texture(u_tex, v_uv).rgb * w0;
    acc += (texture(u_tex, v_uv + u_texel_dir * 1.0).rgb + texture(u_tex, v_uv - u_texel_dir * 1.0).rgb) * w1;
    acc += (texture(u_tex, v_uv + u_texel_dir * 2.0).rgb + texture(u_tex, v_uv - u_texel_dir * 2.0).rgb) * w2;
    acc += (texture(u_tex, v_uv + u_texel_dir * 3.0).rgb + texture(u_tex, v_uv - u_texel_dir * 3.0).rgb) * w3;
    acc += (texture(u_tex, v_uv + u_texel_dir * 4.0).rgb + texture(u_tex, v_uv - u_texel_dir * 4.0).rgb) * w4;
    f_color = vec4(acc, 1.0);
}
