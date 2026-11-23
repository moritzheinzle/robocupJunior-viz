#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
uniform mat4 u_vp;
uniform mat4 u_model;
out vec3 v_normal;
void main() {
    v_normal = in_normal;
    gl_Position = u_vp * u_model * vec4(in_pos, 1.0);
}
