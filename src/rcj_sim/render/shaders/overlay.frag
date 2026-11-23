#version 330 core
in vec4 v_color;
in vec2 v_uv;
out vec4 f_color;
void main() {
    float edge = 1.0 - smoothstep(0.55, 1.0, length(v_uv));
    f_color = vec4(v_color.rgb, v_color.a * edge);
}
