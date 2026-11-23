#version 330 core
layout(location = 0) in vec3 in_pos;
#ifdef INSTANCED
layout(location = 4) in vec4 in_inst; // (x, y, z, scale_y)
#endif
uniform mat4 u_light_vp;
uniform mat4 u_model;
void main() {
#ifdef INSTANCED
    vec3 local_pos = vec3(in_pos.x, in_pos.y * max(in_inst.w, 0.0001), in_pos.z) + in_inst.xyz;
    gl_Position = u_light_vp * u_model * vec4(local_pos, 1.0);
#else
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
#endif
}
