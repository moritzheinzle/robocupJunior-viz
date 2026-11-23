#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform float u_threshold;
uniform float u_soft_knee;
out vec4 f_color;

void main() {
    vec3 c = texture(u_scene, v_uv).rgb;
    float br = max(c.r, max(c.g, c.b));
    float knee = u_threshold * u_soft_knee + 1e-5;
    float soft = br - u_threshold + knee;
    soft = clamp(soft, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee);
    float contrib = max(soft, br - u_threshold) / max(br, 1e-5);
    f_color = vec4(c * max(contrib, 0.0), 1.0);
}
