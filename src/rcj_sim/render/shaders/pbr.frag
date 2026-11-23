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

// Overhead Area Diffusers (up to MAX_DIFFUSERS softbox panels above maze)
#ifndef MAX_DIFFUSERS
#define MAX_DIFFUSERS 6
#endif
#ifndef SHADOW_MAP_SIZE
#define SHADOW_MAP_SIZE 2048.0
#endif
#ifndef LED_SHADOW_MAP_SIZE
#define LED_SHADOW_MAP_SIZE 384.0
#endif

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
uniform int u_raytraced_fx;

// Maze-Grid Raytracing & Quality / HDR controls
uniform sampler2D u_maze_grid;
uniform ivec2 u_maze_dims;
uniform float u_maze_tile_size;
uniform float u_maze_wall_h;
uniform int u_rt_reflections;
uniform int u_rt_soft_shadows_gi;
uniform int u_material_detail;
uniform int u_hdr_mode;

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
    float spread = (1.8 * u_shadow_softness) / SHADOW_MAP_SIZE;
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
    float t = 1.5 / LED_SHADOW_MAP_SIZE;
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

vec3 FloorTypeColor(int ftype) {
    if (ftype == 1) return vec3(0.05, 0.05, 0.06);       // black
    if (ftype == 2) return vec3(0.62, 0.65, 0.68);       // silver
    if (ftype == 3) return vec3(0.11, 0.30, 0.68);       // blue
    if (ftype == 4) return vec3(0.65, 0.12, 0.12);       // red
    if (ftype == 5) return vec3(0.55, 0.56, 0.54);       // ramp
    return vec3(0.78, 0.79, 0.77);                       // white
}

vec3 VictimHintColor(int vhint) {
    if (vhint == 1) return vec3(0.85, 0.72, 0.22);       // smiley warm yellow
    if (vhint == 2) return vec3(0.82, 0.18, 0.16);       // red
    if (vhint == 3) return vec3(0.88, 0.76, 0.18);       // yellow
    if (vhint == 4) return vec3(0.18, 0.65, 0.28);       // green
    return vec3(0.0);
}

// 2D Maze-Grid DDA Raytracer: intersects maze walls [0..u_maze_wall_h] and floor y=0.
// Returns true on hit; hit_kind: 1 = wall, 2 = floor.
bool TraceMazeGrid(
    vec3 ro, vec3 rd, float max_t, int max_steps,
    out int hit_kind, out vec3 hit_pos, out vec3 hit_n, out vec3 hit_albedo
) {
    hit_kind = 0;
    hit_pos = ro;
    hit_n = vec3(0.0, 1.0, 0.0);
    hit_albedo = vec3(0.75);
    if (u_maze_dims.x <= 0 || u_maze_dims.y <= 0 || u_maze_tile_size <= 0.01) return false;

    float ts = u_maze_tile_size;
    float t_cur = 0.004;
    vec3 p = ro + rd * t_cur;

    // Floor plane intersection limit
    float t_floor = (rd.y < -1e-4 && p.y > 0.0) ? min(max_t, -ro.y / rd.y) : max_t;
    float t_limit = min(max_t, t_floor);

    int cx = int(floor(p.x / ts));
    int cz = int(floor(p.z / ts));
    int step_x = (rd.x >= 0.0) ? 1 : -1;
    int step_z = (rd.z >= 0.0) ? 1 : -1;

    float inv_x = (abs(rd.x) > 1e-6) ? (1.0 / rd.x) : 1e6;
    float inv_z = (abs(rd.z) > 1e-6) ? (1.0 / rd.z) : 1e6;
    float next_x = (float(cx + (step_x > 0 ? 1 : 0)) * ts - ro.x) * inv_x;
    float next_z = (float(cz + (step_z > 0 ? 1 : 0)) * ts - ro.z) * inv_z;
    if (abs(rd.x) <= 1e-6) next_x = 1e6;
    if (abs(rd.z) <= 1e-6) next_z = 1e6;
    float dt_x = abs(ts * inv_x);
    float dt_z = abs(ts * inv_z);

    for (int s = 0; s < 16; ++s) {
        if (s >= max_steps) break;
        if (cx < 0 || cz < 0 || cx >= u_maze_dims.x || cz >= u_maze_dims.y) break;

        vec4 cell = texelFetch(u_maze_grid, ivec2(cx, cz), 0);
        int wmask = int(cell.r * 255.0 + 0.5);

        bool step_along_x = (next_x < next_z);
        float t_next = step_along_x ? next_x : next_z;
        if (t_next > t_limit) break;

        float y_hit = ro.y + rd.y * t_next;
        if (y_hit >= -0.005 && y_hit <= u_maze_wall_h) {
            bool has_wall = false;
            vec3 wn = vec3(0.0);
            if (step_along_x) {
                if (step_x > 0) { has_wall = (wmask & 2) != 0; wn = vec3(-1.0, 0.0, 0.0); }
                else            { has_wall = (wmask & 8) != 0; wn = vec3( 1.0, 0.0, 0.0); }
            } else {
                if (step_z > 0) { has_wall = (wmask & 4) != 0; wn = vec3(0.0, 0.0, -1.0); }
                else            { has_wall = (wmask & 1) != 0; wn = vec3(0.0, 0.0,  1.0); }
            }
            if (has_wall) {
                hit_kind = 1;
                hit_pos = ro + rd * t_next;
                hit_n = wn;
                int vhint = int(cell.b * 255.0 + 0.5);
                hit_albedo = mix(vec3(0.84, 0.84, 0.82), VictimHintColor(vhint), (vhint > 0) ? 0.22 : 0.0);
                return true;
            }
        }

        if (step_along_x) {
            cx += step_x;
            next_x += dt_x;
        } else {
            cz += step_z;
            next_z += dt_z;
        }
    }

    if (rd.y < -1e-4 && t_floor < max_t && ro.y > 0.002) {
        vec3 fp = ro + rd * t_floor;
        int fx = int(floor(fp.x / ts));
        int fz = int(floor(fp.z / ts));
        if (fx >= 0 && fz >= 0 && fx < u_maze_dims.x && fz < u_maze_dims.y) {
            vec4 fcell = texelFetch(u_maze_grid, ivec2(fx, fz), 0);
            if (fcell.a > 0.5) {
                hit_kind = 2;
                hit_pos = fp;
                hit_n = vec3(0.0, 1.0, 0.0);
                hit_albedo = FloorTypeColor(int(fcell.g * 255.0 + 0.5));
                return true;
            }
        }
    }
    return false;
}

float TraceMazeShadow(vec3 ro, vec3 rd, float max_t) {
    int hk; vec3 hp; vec3 hn; vec3 ha;
    return TraceMazeGrid(ro, rd, max_t, 8, hk, hp, hn, ha) ? 0.18 : 1.0;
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

    if (u_material_detail != 0) {
        if (u_metallic > 0.65) {
            // Brushed anodized aluminum micro-grain along extrusion axis
            float brush = WorldNoise3D(vec3(v_world_pos.x * 160.0, v_world_pos.y * 14.0, v_world_pos.z * 160.0));
            roughness = clamp(roughness * mix(0.82, 1.24, brush), 0.12, 0.55);
            albedo *= mix(0.93, 1.06, brush);
        } else if (N_geom.y > 0.88 && u_maze_tile_size > 0.05) {
            // Subtle tile-seam bevel & grout darkening along 30 cm RCJ grid
            vec2 tile_uv = fract(v_world_pos.xz / u_maze_tile_size);
            float edge = min(min(tile_uv.x, 1.0 - tile_uv.x), min(tile_uv.y, 1.0 - tile_uv.y));
            float seam = smoothstep(0.0, 0.018, edge);
            albedo *= mix(0.76, 1.0, seam);
            roughness = clamp(mix(0.78, roughness, seam), 0.06, 0.98);
        }
    }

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
        if (i > 0 && u_rt_soft_shadows_gi != 0) {
            vis *= TraceMazeShadow(v_world_pos + N_geom * 0.004, L_diff, min(diff_dist, 1.8));
        }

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
        if (u_led_brightness[i] <= 0.001) continue;
        vec3 to_led = u_led_pos[i] - v_world_pos;
        float dist = length(to_led);
        vec3 L_led = to_led / max(dist, 0.0001);
        float spot_cos = dot(-L_led, normalize(u_led_dir[i]));
        float spot = smoothstep(u_led_cone_cos - 0.15, min(1.0, u_led_cone_cos + 0.25), spot_cos);
        if (spot <= 0.001) continue;
        float atten = 1.0 / (1.0 + u_led_falloff * dist * dist * 18.0);
        float led_vis = LedShadowPCF(i, v_led_space[i], N_geom, L_led);
        if (led_vis <= 0.001) continue;
        vec3 radiance = led_color * (u_led_brightness[i] * atten * spot * led_vis);
        Lo += EvalLight(N, V, L_led, radiance, albedo, roughness, F0);
    }

    // 3. Indirect bounce + analytic raytraced reflections & contact/corner AO
    float NdotV = max(dot(N, V), 0.0);
    vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
    vec3 prim_col = (u_num_diffusers > 0) ? u_diff_color[0] : vec3(1.0);
    vec3 prim_pos = (u_num_diffusers > 0) ? u_diff_pos[0] : vec3(0.9, 1.6, 0.9);
    vec3 env_spec = SampleArenaEnv(R, roughness, prim_col) * F_ibl * (1.0 - 0.65 * roughness);

    if (u_raytraced_fx != 0 && u_rt_reflections != 0) {
        // 3a. Maze-grid raytraced reflection of actual walls & floor tiles
        vec3 rt_refl = vec3(0.0);
        float rt_alpha = 0.0;
        if (roughness < 0.78) {
            int r_kind; vec3 r_pos; vec3 r_n; vec3 r_alb;
            if (TraceMazeGrid(v_world_pos + N_geom * 0.004, R, 2.2, 12, r_kind, r_pos, r_n, r_alb)) {
                float r_dist = length(r_pos - v_world_pos);
                float r_fade = exp(-0.75 * r_dist);
                float r_lit = (r_kind == 1) ? mix(0.45, 0.95, clamp(r_pos.y / max(u_maze_wall_h, 0.05), 0.0, 1.0)) : 0.85;
                rt_refl = r_alb * prim_col * r_lit;
                rt_alpha = r_fade * (1.0 - smoothstep(0.18, 0.78, roughness));
            }
        }
        // 3b. Raytrace reflected ray against all active overhead softbox panels
        vec3 panel_refl = vec3(0.0);
        for (int i = 0; i < MAX_DIFFUSERS; ++i) {
            if (i >= u_num_diffusers) break;
            if (R.y > 0.02) {
                vec3 dp = u_diff_pos[i];
                float t_hit = (dp.y - v_world_pos.y) / R.y;
                if (t_hit > 0.0) {
                    vec3 hit = v_world_pos + R * t_hit;
                    float hs = max(u_diff_size[i] * 0.5, 0.05);
                    vec2 d_edge = abs(hit.xz - dp.xz) / hs;
                    float edge_dist = max(d_edge.x, d_edge.y);
                    float cone_blur = mix(0.04, 0.85, roughness * roughness);
                    float panel = 1.0 - smoothstep(1.0 - cone_blur, 1.0 + cone_blur, edge_dist);
                    panel_refl += u_diff_color[i] * u_diff_intensity[i] * panel * (1.0 / (1.0 + 0.12 * t_hit * t_hit));
                }
            }
        }
        vec3 combined_refl = mix(env_spec * 0.6 + panel_refl * 0.85, rt_refl, rt_alpha * 0.85) * F_ibl;
        env_spec = mix(env_spec, combined_refl, 1.0 - 0.45 * roughness);
    }

    float hemi = 0.5 + 0.5 * N.y;
    float center_falloff = 1.0 / (1.0 + 0.08 * dot(v_world_pos - prim_pos, v_world_pos - prim_pos));
    vec3 bounce = mix(vec3(0.42, 0.42, 0.41), prim_col * 0.65, hemi) * albedo * (1.0 - u_metallic);
    float contact_ao = mix(0.76, 1.0, smoothstep(0.0, 0.025, v_world_pos.y));
    vec3 gi_bleed = vec3(0.0);
    if (u_raytraced_fx != 0) {
        float h_ao = mix(0.64, 1.0, smoothstep(0.0, 0.045, v_world_pos.y));
        float spec_ao = mix(0.74, 1.0, smoothstep(0.0, 0.06, v_world_pos.y));
        contact_ao = min(contact_ao, h_ao);

        if (u_rt_soft_shadows_gi != 0) {
            // 3-ray stratified hemisphere trace in maze grid for true corner AO + 1-bounce color bleed GI
            vec3 up_ref = (abs(N_geom.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            vec3 tx = normalize(cross(up_ref, N_geom));
            vec3 ty = cross(N_geom, tx);
            float ign = InterleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
            float rt_ao = 0.0;
            for (int k = 0; k < 3; ++k) {
                float ang = ign + float(k) * 2.0943951;
                vec3 ray_d = normalize(N_geom * 0.72 + (tx * cos(ang) + ty * sin(ang)) * 0.69);
                int gk; vec3 gp; vec3 gn; vec3 ga;
                if (TraceMazeGrid(v_world_pos + N_geom * 0.004, ray_d, 0.24, 3, gk, gp, gn, ga)) {
                    float d = length(gp - v_world_pos);
                    rt_ao += smoothstep(0.01, 0.24, d);
                    gi_bleed += ga * (1.0 - smoothstep(0.02, 0.24, d)) * 0.26;
                } else {
                    rt_ao += 1.0;
                }
            }
            rt_ao /= 3.0;
            gi_bleed /= 3.0;
            contact_ao *= mix(0.55, 1.0, rt_ao);
            spec_ao *= mix(0.65, 1.0, rt_ao);
        }
        env_spec *= spec_ao;
    }
    vec3 ambient = ((bounce + gi_bleed * albedo * (1.0 - u_metallic)) * u_bounce_intensity * center_falloff + env_spec * u_bounce_intensity) * contact_ao;

    vec3 color = (ambient + Lo) * u_exposure;
    if (u_hdr_mode != 0) {
        f_color = vec4(max(color, vec3(0.0)), 1.0);
        return;
    }
    // ACES Filmic tone mapping (direct LDR path)
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    f_color = vec4(color, 1.0);
}
