#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_tangent;
#ifdef INSTANCED
layout(location = 4) in vec4 in_inst; // (x, y, z, scale_y)
#endif

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform mat4 u_light_vp;
uniform mat4 u_led_vp[2];

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_tangent;
out vec2 v_uv;
out vec4 v_light_space;
out vec4 v_led_space[2];

void main() {
#ifdef INSTANCED
    float sy = max(in_inst.w, 0.0001);
    vec3 local_pos = vec3(in_pos.x, in_pos.y * sy, in_pos.z) + in_inst.xyz;
    vec3 local_nrm = normalize(vec3(in_normal.x, in_normal.y / sy, in_normal.z));
    vec3 local_tan = normalize(vec3(in_tangent.x, in_tangent.y * sy, in_tangent.z));
    vec4 world_pos = u_model * vec4(local_pos, 1.0);
    v_normal = normalize(u_normal_mat * local_nrm);
    v_tangent = normalize(u_normal_mat * local_tan);
#else
    vec4 world_pos = u_model * vec4(in_pos, 1.0);
    v_normal = normalize(u_normal_mat * in_normal);
    v_tangent = normalize(u_normal_mat * in_tangent);
#endif
    v_world_pos = world_pos.xyz;
    v_uv = in_uv;
    v_light_space = u_light_vp * world_pos;
    v_led_space[0] = u_led_vp[0] * world_pos;
    v_led_space[1] = u_led_vp[1] * world_pos;
    gl_Position = u_vp * world_pos;
}
