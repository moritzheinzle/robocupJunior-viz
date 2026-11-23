#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec4 in_color;
layout(location = 2) in vec2 in_uv;
uniform mat4 u_vp;
out vec4 v_color;
out vec2 v_uv;
void main() {
    v_color = in_color;
    v_uv = in_uv;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
