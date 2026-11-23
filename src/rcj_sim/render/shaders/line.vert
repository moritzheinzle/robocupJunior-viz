#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_color;
uniform mat4 u_vp;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
