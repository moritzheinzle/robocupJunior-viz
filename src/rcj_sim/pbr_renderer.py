"""ModernGL PBR renderer with PCF soft shadows and dual lighting (arena + robot LEDs)."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
import moderngl
import numpy as np
from .math3d import (
    kelvin_to_rgb,
    mat4_identity,
    mat4_look_at,
    mat4_ortho,
    mat4_perspective,
    mat4_scale,
    mat4_translate,
    to_gl,
)
from .mesh_builder import MeshData
from .textures import PBRTextureSet

SHADOW_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
uniform mat4 u_light_vp;
uniform mat4 u_model;
void main() {
    gl_Position = u_light_vp * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAG = """
#version 330 core
void main() {}
"""

PBR_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec3 in_tangent;

uniform mat4 u_vp;
uniform mat4 u_model;
uniform mat4 u_light_vp;
uniform mat4 u_led_vp[2];

out vec3 v_world_pos;
out vec3 v_normal;
out vec3 v_tangent;
out vec2 v_uv;
out vec4 v_light_space;
out vec4 v_led_space[2];

void main() {
    vec4 world_pos = u_model * vec4(in_pos, 1.0);
    v_world_pos = world_pos.xyz;
    mat3 nmat = mat3(transpose(inverse(u_model)));
    v_normal = normalize(nmat * in_normal);
    v_tangent = normalize(nmat * in_tangent);
    v_uv = in_uv;
    v_light_space = u_light_vp * world_pos;
    v_led_space[0] = u_led_vp[0] * world_pos;
    v_led_space[1] = u_led_vp[1] * world_pos;
    gl_Position = u_vp * world_pos;
}
"""

PBR_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec3 v_tangent;
in vec2 v_uv;
in vec4 v_light_space;
in vec4 v_led_space[2];

uniform sampler2D u_albedo_map;
uniform sampler2D u_roughness_map;
uniform sampler2D u_normal_map;
uniform sampler2DShadow u_shadow_map;
uniform sampler2DShadow u_led_shadow_map[2];

uniform vec3 u_cam_pos;
uniform float u_metallic;

// Overhead Area Diffusers (up to 6 softbox panels above maze)
const int MAX_DIFFUSERS = 6;
uniform int u_num_diffusers;
uniform vec3 u_diff_pos[MAX_DIFFUSERS];
uniform float u_diff_size[MAX_DIFFUSERS];
uniform vec3 u_diff_color[MAX_DIFFUSERS];
uniform float u_diff_intensity[MAX_DIFFUSERS];
uniform float u_shadow_softness;
uniform int u_shadow_taps;
uniform float u_bounce_intensity;
uniform float u_exposure;
uniform float u_surface_noise;
uniform float u_noise_seed;

// Robot side-mounted LEDs (0 = left, 1 = right)
uniform vec3 u_led_pos[2];
uniform vec3 u_led_dir[2];
uniform float u_led_brightness[2];
uniform float u_led_falloff;
uniform float u_led_cone_cos;

out vec4 f_color;

const float PI = 3.14159265359;

float Hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float WorldNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = Hash31(i + vec3(0, 0, 0));
    float n100 = Hash31(i + vec3(1, 0, 0));
    float n010 = Hash31(i + vec3(0, 1, 0));
    float n110 = Hash31(i + vec3(1, 1, 0));
    float n001 = Hash31(i + vec3(0, 0, 1));
    float n101 = Hash31(i + vec3(1, 0, 1));
    float n011 = Hash31(i + vec3(0, 1, 1));
    float n111 = Hash31(i + vec3(1, 1, 1));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 0.0001);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    return GeometrySchlickGGX(max(dot(N, V), 0.0), roughness) *
           GeometrySchlickGGX(max(dot(N, L), 0.0), roughness);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 EvalLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float roughness, vec3 F0) {
    vec3 H = normalize(V + L);
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = FresnelSchlick(max(dot(H, V), 0.0), F0);

    vec3 num = NDF * G * F;
    float denom = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + 0.0001;
    vec3 specular = num / denom;

    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - u_metallic);
    float NdotL = max(dot(N, L), 0.0);
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

const vec2 POISSON_DISK[16] = vec2[](
    vec2(-0.94201624, -0.39906216), vec2(0.94558609, -0.76890725),
    vec2(-0.09418410, -0.92938870), vec2(0.34495938,  0.29387760),
    vec2(-0.91588581,  0.45771432), vec2(-0.81544232, -0.87912464),
    vec2(-0.38277543,  0.27676845), vec2(0.97484398,  0.75648379),
    vec2(0.44323325, -0.97511554), vec2(0.53742981, -0.47373420),
    vec2(-0.26496911, -0.41893023), vec2(0.79197514,  0.19090188),
    vec2(-0.24188840,  0.99706507), vec2(-0.81409955,  0.91437590),
    vec2(0.19984126,  0.78641367), vec2(0.14383161, -0.14100790)
);

float InterleavedGradientNoise(vec2 p) {
    vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
    return fract(magic.z * fract(dot(p, magic.xy)));
}

float ShadowPCF(vec4 light_space, vec3 N, vec3 L) {
    vec3 proj = light_space.xyz / light_space.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 1.0;
    }
    float bias = max(0.0022 * (1.0 - dot(N, L)), 0.0005);
    float angle = InterleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
    float s = sin(angle);
    float c = cos(angle);
    mat2 rot = mat2(c, -s, s, c);
    float spread = (1.8 * u_shadow_softness) / 2048.0;
    int taps = clamp(u_shadow_taps, 1, 16);
    float shadow = 0.0;
    for (int i = 0; i < taps; ++i) {
        vec2 offset = (rot * POISSON_DISK[i]) * spread;
        shadow += texture(u_shadow_map, vec3(proj.xy + offset, proj.z - bias));
    }
    return shadow / float(taps);
}

float LedShadowPCF(int idx, vec4 led_space, vec3 N, vec3 L) {
    if (led_space.w <= 0.001) return 0.0;
    vec3 proj = led_space.xyz / led_space.w;
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 0.0;
    }
    float bias = max(0.003 * (1.0 - dot(N, L)), 0.0008);
    float t = 1.5 / 384.0;
    float s = 0.0;
    if (idx == 0) {
        s += texture(u_led_shadow_map[0], vec3(proj.xy, proj.z - bias));
        s += texture(u_led_shadow_map[0], vec3(proj.xy + vec2( t,  0), proj.z - bias));
        s += texture(u_led_shadow_map[0], vec3(proj.xy + vec2(-t,  0), proj.z - bias));
        s += texture(u_led_shadow_map[0], vec3(proj.xy + vec2( 0,  t), proj.z - bias));
        s += texture(u_led_shadow_map[0], vec3(proj.xy + vec2( 0, -t), proj.z - bias));
    } else {
        s += texture(u_led_shadow_map[1], vec3(proj.xy, proj.z - bias));
        s += texture(u_led_shadow_map[1], vec3(proj.xy + vec2( t,  0), proj.z - bias));
        s += texture(u_led_shadow_map[1], vec3(proj.xy + vec2(-t,  0), proj.z - bias));
        s += texture(u_led_shadow_map[1], vec3(proj.xy + vec2( 0,  t), proj.z - bias));
        s += texture(u_led_shadow_map[1], vec3(proj.xy + vec2( 0, -t), proj.z - bias));
    }
    return s / 5.0;
}

vec3 SampleArenaEnv(vec3 R, float roughness, vec3 sun_color) {
    // Procedural competition-hall dome: bright overhead softbox panels + neutral walls + floor bounce
    float up = clamp(R.y, -1.0, 1.0);
    vec3 sky = mix(vec3(0.35, 0.37, 0.40), sun_color * 0.92, smoothstep(0.0, 0.85, up));
    // Overhead softbox grid highlights for crisp metallic/specular reflections
    float softbox = smoothstep(0.55, 0.92, R.y) *
                    smoothstep(0.25, 0.75, abs(sin(R.x * 5.0)) * abs(sin(R.z * 5.0)));
    sky += sun_color * softbox * (1.35 * (1.0 - roughness));
    vec3 ground = vec3(0.26, 0.26, 0.25);
    return mix(ground, sky, smoothstep(-0.15, 0.15, up));
}

void main() {
    vec3 albedo_srgb = texture(u_albedo_map, v_uv).rgb;
    vec3 albedo = pow(albedo_srgb, vec3(2.2));
    float roughness = clamp(texture(u_roughness_map, v_uv).r, 0.06, 0.98);

    // World-space macro variation + adjustable random surface noise on walls/floors/victims
    if (u_metallic < 0.2) {
        float w_macro = WorldNoise3D(v_world_pos * 2.8) * 0.65 + WorldNoise3D(v_world_pos * 7.5) * 0.35;
        albedo *= mix(0.92, 1.04, w_macro);
        roughness = clamp(roughness + (w_macro - 0.5) * 0.14, 0.08, 0.98);
        if (u_surface_noise > 0.001) {
            float n_lg = WorldNoise3D(v_world_pos * 18.0 + vec3(u_noise_seed));
            float n_sm = WorldNoise3D(v_world_pos * 78.0 + vec3(u_noise_seed * 1.73));
            float n = ((n_lg * 0.45 + n_sm * 0.55) - 0.5) * u_surface_noise;
            albedo = clamp(albedo * (1.0 + n * 0.65) + vec3(n * 0.12), 0.01, 1.0);
            roughness = clamp(roughness + n * 0.25, 0.06, 0.98);
        }
    }

    vec3 N_geom = normalize(v_normal);
    vec3 T = normalize(v_tangent - dot(v_tangent, N_geom) * N_geom);
    vec3 B = cross(N_geom, T);
    mat3 TBN = mat3(T, B, N_geom);
    vec3 n_tan = texture(u_normal_map, v_uv).xyz * 2.0 - 1.0;
    vec3 N = normalize(TBN * n_tan);

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 F0 = mix(vec3(0.04), albedo, u_metallic);

    vec3 Lo = vec3(0.0);
    vec3 R = reflect(-V, N);

    // 1. Overhead Area Diffusers (softbox panels above the maze)
    for (int i = 0; i < MAX_DIFFUSERS; ++i) {
        if (i >= u_num_diffusers) break;
        vec3 d_pos = u_diff_pos[i];
        float half_sz = max(u_diff_size[i] * 0.5, 0.05);
        vec3 diff_pt = vec3(
            clamp(v_world_pos.x, d_pos.x - half_sz, d_pos.x + half_sz),
            d_pos.y,
            clamp(v_world_pos.z, d_pos.z - half_sz, d_pos.z + half_sz)
        );
        vec3 to_diff = diff_pt - v_world_pos;
        float diff_dist = length(to_diff);
        vec3 L_diff = to_diff / max(diff_dist, 0.0001);
        float emitter_cos = max(dot(-L_diff, vec3(0.0, -1.0, 0.0)), 0.14);
        float diff_atten = emitter_cos / (1.0 + 0.14 * diff_dist * diff_dist);
        float vis = (i == 0) ? ShadowPCF(v_light_space, N_geom, normalize(d_pos - v_world_pos)) : 1.0;

        float t_plane = (d_pos.y - v_world_pos.y) / (abs(R.y) > 0.01 ? R.y : 0.01);
        vec3 spec_pt = diff_pt;
        if (t_plane > 0.0) {
            vec3 hit = v_world_pos + R * t_plane;
            spec_pt = vec3(
                clamp(hit.x, d_pos.x - half_sz, d_pos.x + half_sz),
                d_pos.y,
                clamp(hit.z, d_pos.z - half_sz, d_pos.z + half_sz)
            );
        }
        vec3 L_spec = normalize(spec_pt - v_world_pos);
        vec3 H_spec = normalize(V + L_spec);
        float NDF_d = DistributionGGX(N, H_spec, roughness);
        float G_d = GeometrySmith(N, V, L_spec, roughness);
        vec3 F_d = FresnelSchlick(max(dot(H_spec, V), 0.0), F0);
        vec3 spec_d = (NDF_d * G_d * F_d) / (4.0 * max(dot(N, V), 0.0) * max(dot(N, L_spec), 0.0) + 0.0001);
        vec3 kD_d = (vec3(1.0) - F_d) * (1.0 - u_metallic);
        vec3 diff_rad = u_diff_color[i] * (u_diff_intensity[i] * diff_atten);
        Lo += vis * (kD_d * albedo / PI * max(dot(N, L_diff), 0.0) + spec_d * max(dot(N, L_spec), 0.0)) * diff_rad;
    }

    // 2. Robot side-mounted LEDs (warm-white 5500K spot/point lights with real shadow maps)
    vec3 led_color = vec3(1.0, 0.97, 0.92);
    for (int i = 0; i < 2; ++i) {
        vec3 to_led = u_led_pos[i] - v_world_pos;
        float dist = length(to_led);
        vec3 L_led = to_led / max(dist, 0.0001);
        float atten = 1.0 / (1.0 + u_led_falloff * dist * dist * 18.0);
        float spot_cos = dot(-L_led, normalize(u_led_dir[i]));
        float spot = smoothstep(u_led_cone_cos - 0.15, min(1.0, u_led_cone_cos + 0.25), spot_cos);
        float led_vis = LedShadowPCF(i, v_led_space[i], N_geom, L_led);
        vec3 radiance = led_color * (u_led_brightness[i] * atten * spot * led_vis);
        Lo += EvalLight(N, V, L_led, radiance, albedo, roughness, F0);
    }

    // 3. Subtle indirect bounce (weighted by downward/upward normal & diffuser proximity, NOT flat)
    float NdotV = max(dot(N, V), 0.0);
    vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
    vec3 prim_col = (u_num_diffusers > 0) ? u_diff_color[0] : vec3(1.0);
    vec3 prim_pos = (u_num_diffusers > 0) ? u_diff_pos[0] : vec3(0.9, 1.6, 0.9);
    vec3 env_spec = SampleArenaEnv(R, roughness, prim_col) * F_ibl * (1.0 - 0.65 * roughness);

    float hemi = 0.5 + 0.5 * N.y;
    float center_falloff = 1.0 / (1.0 + 0.08 * dot(v_world_pos - prim_pos, v_world_pos - prim_pos));
    vec3 bounce = mix(vec3(0.42, 0.42, 0.41), prim_col * 0.65, hemi) * albedo * (1.0 - u_metallic);
    float contact_ao = mix(0.76, 1.0, smoothstep(0.0, 0.025, v_world_pos.y));
    vec3 ambient = (bounce * u_bounce_intensity * center_falloff + env_spec * u_bounce_intensity) * contact_ao;

    vec3 color = (ambient + Lo) * u_exposure;
    // ACES Filmic tone mapping
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    f_color = vec4(color, 1.0);
}
"""


MAX_OVERHEAD_LIGHTS = 6

DIFFUSER_VERT = """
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
"""

DIFFUSER_FRAG = """
#version 330 core
in vec3 v_normal;
uniform vec3 u_emissive_color;
uniform float u_emissive_strength;
out vec4 f_color;
void main() {
    // Bottom face (-Y) glows brightly as the softbox diffuser; sides/top are dark housing
    float is_bottom = smoothstep(-0.3, -0.9, v_normal.y);
    vec3 housing = vec3(0.08, 0.085, 0.095);
    vec3 glow = u_emissive_color * min(u_emissive_strength, 1.6);
    vec3 col = mix(housing, glow, is_bottom);
    col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
    f_color = vec4(col, 1.0);
}
"""


@dataclass
class OverheadLight:
    enabled: bool = True
    intensity: float = 3.2
    height: float = 1.65
    offset_x: float = 0.0
    offset_z: float = 0.0
    size: float = 1.05
    kelvin: float = 5200.0


@dataclass
class LightingSettings:
    overhead_lights: list[OverheadLight] = field(default_factory=lambda: [OverheadLight()])
    show_light_fixtures: bool = True
    shadow_softness: float = 1.6
    bounce_intensity: float = 0.55
    exposure: float = 1.15
    surface_noise: float = 0.0
    noise_seed: float = 0.0
    led_left_brightness: float = 1.35
    led_right_brightness: float = 1.35
    led_falloff: float = 1.0
    led_cone_deg: float = 140.0


@dataclass
class GPUMaterial:
    albedo: moderngl.Texture
    roughness: moderngl.Texture
    normal: moderngl.Texture
    metallic: float = 0.0

    def release(self) -> None:
        for tex in (self.albedo, self.roughness, self.normal):
            try:
                tex.release()
            except Exception:
                pass


@dataclass
class GPUDrawItem:
    vao: moderngl.VertexArray
    shadow_vao: moderngl.VertexArray
    material: GPUMaterial
    model_matrix: np.ndarray
    model_bytes: bytes
    vbo: moderngl.Buffer | None = None
    ibo: moderngl.Buffer | None = None

    def release(self) -> None:
        for obj in (self.vao, self.shadow_vao, self.vbo, self.ibo):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass


class PBRRenderer:
    """Manages ModernGL PBR programs, shadow map FBO, and scene draw items."""

    def __init__(self, ctx: moderngl.Context, maze_extent_m: float) -> None:
        self.ctx = ctx
        self.pbr_prog = ctx.program(vertex_shader=PBR_VERT, fragment_shader=PBR_FRAG)
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VERT, fragment_shader=SHADOW_FRAG)
        self.diffuser_prog = ctx.program(vertex_shader=DIFFUSER_VERT, fragment_shader=DIFFUSER_FRAG)

        # Unit box VAO for visible overhead softbox diffuser fixtures
        self._fixture_vao = self._build_unit_box_vao()

        # 2048x2048 PCF shadow map for primary overhead diffuser
        self.shadow_tex = ctx.depth_texture((2048, 2048))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)

        # 384x384 shadow maps for Left & Right robot LEDs (fast & crisp for local cones)
        self.led_shadow_tex: list[moderngl.Texture] = []
        self.led_shadow_fbo: list[moderngl.Framebuffer] = []
        for _ in range(2):
            tex = ctx.depth_texture((384, 384))
            tex.compare_func = "<="
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.led_shadow_tex.append(tex)
            self.led_shadow_fbo.append(ctx.framebuffer(depth_attachment=tex))
        self.led_proj = mat4_perspective(145.0, 1.0, 0.015, 2.5)
        self.led_vp = [mat4_identity(), mat4_identity()]
        self.led_vp_bytes = to_gl(self.led_vp[0]) + to_gl(self.led_vp[1])

        self.maze_extent_m = maze_extent_m
        self.maze_center = maze_extent_m * 0.5
        self.light_vp = mat4_identity()
        self.light_vp_bytes = to_gl(self.light_vp)
        self._update_diffuser_vp(LightingSettings())

        self.static_items: list[GPUDrawItem] = []
        self.robot_items: list[GPUDrawItem] = []
        self._textures_to_release: list[moderngl.Texture] = []

    def _build_unit_box_vao(self) -> moderngl.VertexArray:
        # 6 faces, pos(3) + normal(3)
        faces = [
            ((-0.5, -0.5,  0.5), ( 0.5, -0.5,  0.5), ( 0.5,  0.5,  0.5), (-0.5,  0.5,  0.5), (0, 0, 1)),
            (( 0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5,  0.5, -0.5), ( 0.5,  0.5, -0.5), (0, 0, -1)),
            (( 0.5, -0.5,  0.5), ( 0.5, -0.5, -0.5), ( 0.5,  0.5, -0.5), ( 0.5,  0.5,  0.5), (1, 0, 0)),
            ((-0.5, -0.5, -0.5), (-0.5, -0.5,  0.5), (-0.5,  0.5,  0.5), (-0.5,  0.5, -0.5), (-1, 0, 0)),
            ((-0.5,  0.5,  0.5), ( 0.5,  0.5,  0.5), ( 0.5,  0.5, -0.5), (-0.5,  0.5, -0.5), (0, 1, 0)),
            ((-0.5, -0.5, -0.5), ( 0.5, -0.5, -0.5), ( 0.5, -0.5,  0.5), (-0.5, -0.5,  0.5), (0, -1, 0)),
        ]
        verts: list[float] = []
        for p0, p1, p2, p3, n in faces:
            for p in (p0, p1, p2, p0, p2, p3):
                verts.extend([*p, *n])
        vbo = self.ctx.buffer(np.asarray(verts, dtype=np.float32).tobytes())
        return self.ctx.vertex_array(self.diffuser_prog, [(vbo, "3f 3f", "in_pos", "in_normal")])

    def upload_material(
        self, pbr: PBRTextureSet, metallic: float = 0.0, repeat: bool = True
    ) -> GPUMaterial:
        h, w = pbr.albedo.shape[:2]
        alb = self.ctx.texture((w, h), 4, pbr.albedo.tobytes())
        alb.build_mipmaps()
        alb.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        alb.repeat_x = repeat
        alb.repeat_y = repeat

        rgh = self.ctx.texture((w, h), 1, pbr.roughness.tobytes())
        rgh.build_mipmaps()
        rgh.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        rgh.repeat_x = repeat
        rgh.repeat_y = repeat

        nrm = self.ctx.texture((w, h), 3, pbr.normal.tobytes())
        nrm.build_mipmaps()
        nrm.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        nrm.repeat_x = repeat
        nrm.repeat_y = repeat

        self._textures_to_release.extend([alb, rgh, nrm])
        return GPUMaterial(albedo=alb, roughness=rgh, normal=nrm, metallic=metallic)

    def upload_solid_material(
        self, rgb: tuple[int, int, int], roughness_val: float, metallic: float = 0.0
    ) -> GPUMaterial:
        alb = np.zeros((4, 4, 4), dtype=np.uint8)
        alb[..., :3] = rgb
        alb[..., 3] = 255
        rgh = np.full((4, 4), int(roughness_val * 255), dtype=np.uint8)
        nrm = np.zeros((4, 4, 3), dtype=np.uint8)
        nrm[..., 0] = 128
        nrm[..., 1] = 128
        nrm[..., 2] = 255
        return self.upload_material(
            PBRTextureSet(albedo=alb, roughness=rgh, normal=nrm), metallic=metallic, repeat=True
        )

    def create_draw_item(
        self, mesh: MeshData, material: GPUMaterial, model_matrix: np.ndarray | None = None
    ) -> GPUDrawItem | None:
        if len(mesh.indices) == 0:
            return None
        vbo = self.ctx.buffer(mesh.vertices.tobytes())
        ibo = self.ctx.buffer(mesh.indices.tobytes())
        vao = self.ctx.vertex_array(
            self.pbr_prog,
            [(vbo, "3f 3f 2f 3f", "in_pos", "in_normal", "in_uv", "in_tangent")],
            index_buffer=ibo,
        )
        shadow_vao = self.ctx.vertex_array(
            self.shadow_prog,
            [(vbo, "3f 32x", "in_pos")],
            index_buffer=ibo,
        )
        m = model_matrix if model_matrix is not None else mat4_identity()
        return GPUDrawItem(
            vao=vao,
            shadow_vao=shadow_vao,
            material=material,
            model_matrix=m,
            model_bytes=to_gl(m),
            vbo=vbo,
            ibo=ibo,
        )

    def clear_static_items(self) -> None:
        for item in self.static_items:
            item.release()
        self.static_items.clear()

    def release_queued_textures(self) -> None:
        for tex in self._textures_to_release:
            try:
                tex.release()
            except Exception:
                pass
        self._textures_to_release.clear()

    def release(self) -> None:
        self.clear_static_items()
        for item in self.robot_items:
            item.release()
        self.robot_items.clear()
        self.release_queued_textures()

    def _diffuser_pos(self, light: OverheadLight) -> np.ndarray:
        return np.array(
            [
                self.maze_center + light.offset_x,
                max(0.35, light.height),
                self.maze_center + light.offset_z,
            ],
            dtype=np.float32,
        )

    def _active_diffusers(self, lighting: LightingSettings) -> list[OverheadLight]:
        active = [l for l in lighting.overhead_lights if l.enabled]
        return active[:MAX_OVERHEAD_LIGHTS]

    def _update_diffuser_vp(self, lighting: LightingSettings) -> None:
        active = self._active_diffusers(lighting)
        prim = active[0] if active else OverheadLight()
        pos = self._diffuser_pos(prim)
        target = np.array([self.maze_center, 0.0, self.maze_center], dtype=np.float32)
        up = np.array([0.0, 0.0, -1.0], dtype=np.float32) if (
            abs(pos[0] - target[0]) < 0.05 and abs(pos[2] - target[2]) < 0.05
        ) else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        light_view = mat4_look_at(pos, target, up)
        half = self.maze_extent_m * 0.78
        light_proj = mat4_ortho(-half, half, -half, half, 0.1, 6.5)
        self.light_vp = light_proj @ light_view
        self.light_vp_bytes = to_gl(self.light_vp)

    def render_shadow_map(
        self,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray] | None = None,
        led_dir: tuple[np.ndarray, np.ndarray] | None = None,
        lighting: LightingSettings | None = None,
    ) -> None:
        if lighting is not None:
            self._update_diffuser_vp(lighting)
        self.ctx.enable(moderngl.DEPTH_TEST)
        # 1. Primary overhead diffuser shadow pass
        self.shadow_fbo.use()
        self.ctx.viewport = (0, 0, 2048, 2048)
        self.ctx.clear(depth=1.0)
        self.shadow_prog["u_light_vp"].write(self.light_vp_bytes)
        for item in self.static_items:
            self.shadow_prog["u_model"].write(item.model_bytes)
            item.shadow_vao.render()
        robot_bytes = to_gl(robot_model)
        for item in self.robot_items:
            self.shadow_prog["u_model"].write(robot_bytes)
            item.shadow_vao.render()

        # 2. Robot side-mounted LED shadow passes (384x384)
        if led_pos is not None and led_dir is not None:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            vp_list: list[bytes] = []
            for i in range(2):
                view = mat4_look_at(led_pos[i], led_pos[i] + led_dir[i], up)
                self.led_vp[i] = self.led_proj @ view
                vp_b = to_gl(self.led_vp[i])
                vp_list.append(vp_b)
                self.led_shadow_fbo[i].use()
                self.ctx.viewport = (0, 0, 384, 384)
                self.ctx.clear(depth=1.0)
                self.shadow_prog["u_light_vp"].write(vp_b)
                for item in self.static_items:
                    self.shadow_prog["u_model"].write(item.model_bytes)
                    item.shadow_vao.render()
            self.led_vp_bytes = vp_list[0] + vp_list[1]

    def render_scene(
        self,
        fbo: moderngl.Framebuffer,
        viewport: tuple[int, int, int, int],
        vp_matrix: np.ndarray,
        cam_pos: np.ndarray,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray],
        led_dir: tuple[np.ndarray, np.ndarray],
        lighting: LightingSettings,
        include_robot: bool = True,
        shadow_taps: int = 16,
    ) -> None:
        fbo.use()
        self.ctx.viewport = viewport
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)
        self.ctx.clear(0.06, 0.07, 0.08, 1.0, depth=1.0)

        vp_bytes = to_gl(vp_matrix)
        p = self.pbr_prog
        p["u_vp"].write(vp_bytes)
        p["u_light_vp"].write(self.light_vp_bytes)
        p["u_led_vp"].write(self.led_vp_bytes)
        p["u_cam_pos"].value = tuple(float(x) for x in cam_pos)

        active = self._active_diffusers(lighting)
        n_diff = len(active)
        d_pos = np.zeros((MAX_OVERHEAD_LIGHTS, 3), dtype=np.float32)
        d_size = np.ones((MAX_OVERHEAD_LIGHTS,), dtype=np.float32)
        d_col = np.zeros((MAX_OVERHEAD_LIGHTS, 3), dtype=np.float32)
        d_int = np.zeros((MAX_OVERHEAD_LIGHTS,), dtype=np.float32)
        for idx, light in enumerate(active):
            d_pos[idx] = self._diffuser_pos(light)
            d_size[idx] = float(light.size)
            d_col[idx] = kelvin_to_rgb(light.kelvin)
            d_int[idx] = float(light.intensity)

        p["u_num_diffusers"].value = n_diff
        p["u_diff_pos"].write(d_pos.tobytes())
        p["u_diff_size"].write(d_size.tobytes())
        p["u_diff_color"].write(d_col.tobytes())
        p["u_diff_intensity"].write(d_int.tobytes())
        p["u_shadow_softness"].value = float(lighting.shadow_softness)
        p["u_shadow_taps"].value = int(shadow_taps)
        p["u_bounce_intensity"].value = float(lighting.bounce_intensity)
        p["u_exposure"].value = float(lighting.exposure)
        p["u_surface_noise"].value = float(lighting.surface_noise)
        p["u_noise_seed"].value = float(lighting.noise_seed)

        p["u_led_pos"].write(
            np.asarray([led_pos[0], led_pos[1]], dtype=np.float32).tobytes()
        )
        p["u_led_dir"].write(
            np.asarray([led_dir[0], led_dir[1]], dtype=np.float32).tobytes()
        )
        p["u_led_brightness"].write(
            np.asarray(
                [lighting.led_left_brightness, lighting.led_right_brightness],
                dtype=np.float32,
            ).tobytes()
        )
        p["u_led_falloff"].value = float(lighting.led_falloff)
        p["u_led_cone_cos"].value = float(math.cos(math.radians(lighting.led_cone_deg * 0.5)))

        self.shadow_tex.use(location=3)
        self.led_shadow_tex[0].use(location=4)
        self.led_shadow_tex[1].use(location=5)
        p["u_albedo_map"].value = 0
        p["u_roughness_map"].value = 1
        p["u_normal_map"].value = 2
        p["u_shadow_map"].value = 3
        p["u_led_shadow_map"].value = (4, 5)

        for item in self.static_items:
            p["u_model"].write(item.model_bytes)
            p["u_metallic"].value = float(item.material.metallic)
            item.material.albedo.use(location=0)
            item.material.roughness.use(location=1)
            item.material.normal.use(location=2)
            item.vao.render()

        if include_robot:
            robot_bytes = to_gl(robot_model)
            for item in self.robot_items:
                p["u_model"].write(robot_bytes)
                p["u_metallic"].value = float(item.material.metallic)
                item.material.albedo.use(location=0)
                item.material.roughness.use(location=1)
                item.material.normal.use(location=2)
                item.vao.render()

        # Render visible overhead softbox diffuser fixtures (only for 3rd-person view, never robot cams)
        if include_robot and lighting.show_light_fixtures and active:
            self.diffuser_prog["u_vp"].write(vp_bytes)
            for idx, light in enumerate(active):
                pos = d_pos[idx]
                model = mat4_translate(float(pos[0]), float(pos[1]), float(pos[2])) @ mat4_scale(
                    float(light.size), 0.035, float(light.size)
                )
                self.diffuser_prog["u_model"].write(to_gl(model))
                self.diffuser_prog["u_emissive_color"].value = tuple(float(c) for c in d_col[idx])
                self.diffuser_prog["u_emissive_strength"].value = float(light.intensity) * 0.45
                self._fixture_vao.render()


LINE_VERT = """
#version 330 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_color;
uniform mat4 u_vp;
out vec3 v_color;
void main() {
    v_color = in_color;
    gl_Position = u_vp * vec4(in_pos, 1.0);
}
"""

LINE_FRAG = """
#version 330 core
in vec3 v_color;
out vec4 f_color;
void main() {
    f_color = vec4(v_color, 1.0);
}
"""


class DebugLinesRenderer:
    """Lightweight 3D line & arrow renderer for ToF rays and desired-heading vectors."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
        self.vbo = ctx.buffer(reserve=4096)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f", "in_pos", "in_color")])

    def render(self, vp_matrix: np.ndarray, segments: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]]) -> None:
        if not segments:
            return
        data = np.empty((len(segments) * 2, 6), dtype=np.float32)
        for i, (p0, p1, col) in enumerate(segments):
            data[i * 2, :3] = p0
            data[i * 2, 3:] = col
            data[i * 2 + 1, :3] = p1
            data[i * 2 + 1, 3:] = col
        self.vbo.orphan(data.nbytes)
        self.vbo.write(data.tobytes())
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.prog["u_vp"].write(to_gl(vp_matrix))
        self.vao.render(mode=moderngl.LINES, vertices=len(segments) * 2)
