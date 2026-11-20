"""Dual 160-degree Kannala-Brandt fisheye camera rig using Cubemap-to-Fisheye GLSL."""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import moderngl
import numpy as np
from OpenGL import GL as gl
from .math3d import mat4_look_at, mat4_perspective
from .pbr_renderer import LightingSettings, PBRRenderer

FISHEYE_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FISHEYE_FRAG = """
#version 330 core
in vec2 v_uv;

uniform samplerCube u_cubemap;
uniform mat3 u_cam_rot;     // camera local (+Z forward, +X right, +Y up) -> world
uniform float u_fov_deg;    // e.g. 160.0
uniform float u_k1;
uniform float u_k2;
uniform float u_k3;
uniform float u_k4;
uniform vec2 u_center;      // principal point in normalized UV (default 0.5, 0.5)
uniform vec2 u_aspect_scale; // (fx/fy, 1.0) or (1.0, 1.0)
uniform int u_circular_mask; // 0 = full-frame rectangular 4:3, 1 = circular barrel mask

out vec4 f_color;

float eval_kb(float th, float k1, float k2, float k3, float k4) {
    float t2 = th * th;
    return th * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))));
}

float eval_kb_deriv(float th, float k1, float k2, float k3, float k4) {
    float t2 = th * th;
    return 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + 9.0 * t2 * k4)));
}

void main() {
    vec2 p = (v_uv - u_center) * 2.0;
    p.x *= u_aspect_scale.x;
    p.y *= u_aspect_scale.y;
    float r = length(p);

    float theta_max = radians(clamp(u_fov_deg, 60.0, 210.0) * 0.5);
    float theta_d_max = eval_kb(theta_max, u_k1, u_k2, u_k3, u_k4);
    float theta_d = r * max(theta_d_max, 0.001);

    // Solve Kannala-Brandt polynomial via Newton-Raphson
    float theta = clamp(theta_d, 0.0, 1.57);
    for (int i = 0; i < 5; ++i) {
        float f = eval_kb(theta, u_k1, u_k2, u_k3, u_k4) - theta_d;
        float df = eval_kb_deriv(theta, u_k1, u_k2, u_k3, u_k4);
        float denom = (df >= 0.0) ? max(df, 0.05) : min(df, -0.05);
        theta -= f / denom;
        theta = clamp(theta, 0.0, 2.0);
    }

    if (u_circular_mask != 0 && theta > theta_max) {
        // Optional circular fisheye lens barrel mask
        float edge = smoothstep(theta_max + 0.02, theta_max, theta);
        f_color = vec4(vec3(0.025) * (1.0 - edge), 1.0);
        return;
    }
    theta = min(theta, 1.70);

    vec2 dir2 = (r > 1e-5) ? (p / r) : vec2(0.0);
    float s = sin(theta);
    float c = cos(theta);
    // Camera local: +X right, +Y up, +Z forward
    vec3 local_ray = vec3(dir2.x * s, dir2.y * s, c);
    vec3 world_ray = normalize(u_cam_rot * local_ray);

    vec3 col = texture(u_cubemap, world_ray).rgb;
    // Subtle natural lens vignetting near 80 deg
    float vig = 1.0 - 0.22 * pow(theta / max(theta_max, 0.01), 2.5);
    f_color = vec4(col * vig, 1.0);
}
"""

# OpenGL cubemap face directions and up vectors matching samplerCube orientation
_CUBE_FACES = [
    (np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),   # +X
    (np.array([-1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),  # -X
    (np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)),    # +Y
    (np.array([0.0, -1.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)),  # -Y
    (np.array([0.0, 0.0, 1.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),   # +Z
    (np.array([0.0, 0.0, -1.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),  # -Z
]


@dataclass
class FisheyeParams:
    fov_deg: float = 160.0
    k1: float = -0.042
    k2: float = 0.012
    k3: float = -0.004
    k4: float = 0.001
    cx_norm: float = 0.5
    cy_norm: float = 0.5
    aspect_ratio: float = 1.0
    circular_mask: bool = False
    fx_norm: float = 0.0
    fy_norm: float = 0.0

    def reset_defaults(self) -> None:
        self.fov_deg = 160.0
        self.k1 = -0.042
        self.k2 = 0.012
        self.k3 = -0.004
        self.k4 = 0.001
        self.cx_norm = 0.5
        self.cy_norm = 0.5
        self.aspect_ratio = 1.0
        self.circular_mask = False
        self.fx_norm = 0.0
        self.fy_norm = 0.0

    def load_calibration_json(self, path: str | Path) -> None:
        """Load OpenCV fisheye calibration JSON (K, D, image_size / fov_deg)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        d = data.get("D", data.get("dist_coeffs", [self.k1, self.k2, self.k3, self.k4]))
        if len(d) >= 4:
            self.k1, self.k2, self.k3, self.k4 = float(d[0]), float(d[1]), float(d[2]), float(d[3])
        if "fov_deg" in data:
            self.fov_deg = float(data["fov_deg"])
        if "K" in data and "image_size" in data:
            k_mat = data["K"]
            w, h = data["image_size"]
            self.cx_norm = float(k_mat[0][2]) / max(float(w), 1.0)
            self.cy_norm = float(k_mat[1][2]) / max(float(h), 1.0)
            self.fx_norm = float(k_mat[0][0]) / max(float(w), 1.0)
            self.fy_norm = float(k_mat[1][1]) / max(float(h), 1.0)
            self.aspect_ratio = float(k_mat[0][0]) / max(float(k_mat[1][1]), 1.0)

    def save_calibration_json(self, path: str | Path, width: int = 640, height: int = 480) -> None:
        """Save FisheyeParams as OpenCV-compatible calibration JSON."""
        if self.fx_norm > 0.0 and self.fy_norm > 0.0:
            fx_px = self.fx_norm * width
            fy_px = self.fy_norm * height
        else:
            fy_px = (width * 0.5) / max(math.tan(math.radians(self.fov_deg * 0.5)), 1e-4)
            fx_px = fy_px * self.aspect_ratio
        k_mat = [
            [fx_px, 0.0, self.cx_norm * width],
            [0.0, fy_px, self.cy_norm * height],
            [0.0, 0.0, 1.0],
        ]
        payload = {
            "fov_deg": float(self.fov_deg),
            "image_size": [int(width), int(height)],
            "K": k_mat,
            "D": [float(self.k1), float(self.k2), float(self.k3), float(self.k4)],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def calibrate_fisheye_from_checkerboards(
    image_dir: Path,
    cols: int,
    rows: int,
    square_size_m: float,
    params: FisheyeParams,
) -> dict[str, float | int]:
    """Run cv2.fisheye.calibrate on a folder of checkerboard images and update params."""
    import cv2

    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    img_paths = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not img_paths:
        raise ValueError(f"No images found in {image_dir}")

    objp = np.zeros((1, cols * rows, 3), np.float32)
    objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    img_shape: tuple[int, int] | None = None
    subpix_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for p in img_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        img_shape = (gray.shape[1], gray.shape[0])
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            refined = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), subpix_crit)
            objpoints.append(objp)
            imgpoints.append(refined.reshape(1, -1, 2))

    if len(objpoints) < 3 or img_shape is None:
        raise ValueError(f"Only {len(objpoints)}/{len(img_paths)} checkerboards detected (need >= 3).")

    k_mat = np.eye(3, dtype=np.float64)
    d_vec = np.zeros((4, 1), dtype=np.float64)
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    rms, _, _, _, _ = cv2.fisheye.calibrate(
        objpoints,
        imgpoints,
        img_shape,
        k_mat,
        d_vec,
        flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-6),
    )

    w, h = img_shape
    params.k1, params.k2, params.k3, params.k4 = (float(d_vec[i, 0]) for i in range(4))
    params.cx_norm = float(k_mat[0, 2]) / max(float(w), 1.0)
    params.cy_norm = float(k_mat[1, 2]) / max(float(h), 1.0)
    params.fx_norm = float(k_mat[0, 0]) / max(float(w), 1.0)
    params.fy_norm = float(k_mat[1, 1]) / max(float(h), 1.0)
    params.aspect_ratio = float(k_mat[0, 0]) / max(float(k_mat[1, 1]), 1.0)
    fx = max(float(k_mat[0, 0]), 1.0)
    params.fov_deg = float(max(60.0, min(200.0, math.degrees(2.0 * math.atan((w * 0.5) / fx)))))
    return {"rms": float(rms), "used": len(objpoints), "total": len(img_paths)}


class _SingleFisheyeCam:
    def __init__(
        self, ctx: moderngl.Context, cube_size: int, out_width: int, out_height: int
    ) -> None:
        self.cube_size = cube_size
        self.out_width = out_width
        self.out_height = out_height
        self.cubemap = ctx.texture_cube((cube_size, cube_size), 4)
        self.cubemap.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.cube_depth = ctx.depth_renderbuffer((cube_size, cube_size))
        fbo_ids = gl.glGenFramebuffers(6)
        self.cube_fbos: list[moderngl.Framebuffer] = []
        for i in range(6):
            fbo_id = int(fbo_ids[i])
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo_id)
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER,
                gl.GL_COLOR_ATTACHMENT0,
                gl.GL_TEXTURE_CUBE_MAP_POSITIVE_X + i,
                self.cubemap.glo,
                0,
            )
            gl.glFramebufferRenderbuffer(
                gl.GL_FRAMEBUFFER,
                gl.GL_DEPTH_ATTACHMENT,
                gl.GL_RENDERBUFFER,
                self.cube_depth.glo,
            )
            self.cube_fbos.append(ctx.detect_framebuffer(fbo_id))
            while gl.glGetError() != gl.GL_NO_ERROR:
                pass
        if ctx.screen is not None:
            ctx.screen.use()

        self.out_tex = ctx.texture((out_width, out_height), 4)
        self.out_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.out_fbo = ctx.framebuffer(color_attachments=[self.out_tex])

    def release(self) -> None:
        fbo_ids = [int(f.glo) for f in self.cube_fbos if getattr(f, "glo", 0)]
        if fbo_ids:
            try:
                gl.glDeleteFramebuffers(len(fbo_ids), (gl.GLuint * len(fbo_ids))(*fbo_ids))
            except Exception:
                pass
        self.cube_fbos.clear()
        for obj in (self.cubemap, self.cube_depth, self.out_tex, self.out_fbo):
            try:
                obj.release()
            except Exception:
                pass


class DualFisheyeRig:
    """Renders Left and Right 160-degree Kannala-Brandt 4:3 fisheye feeds for the CM5 robot."""

    def __init__(
        self,
        ctx: moderngl.Context,
        cube_size: int = 320,
        out_width: int = 640,
        out_height: int = 480,
    ) -> None:
        self.ctx = ctx
        self.out_width = out_width
        self.out_height = out_height
        self.left = _SingleFisheyeCam(ctx, cube_size, out_width, out_height)
        self.right = _SingleFisheyeCam(ctx, cube_size, out_width, out_height)
        self.victim_cam = _SingleFisheyeCam(ctx, cube_size, out_width, out_height)
        self.cube_proj = mat4_perspective(90.0, 1.0, 0.008, 8.0)

        self.prog = ctx.program(vertex_shader=FISHEYE_VERT, fragment_shader=FISHEYE_FRAG)
        quad = np.array(
            [
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                 1.0,  1.0, 1.0, 1.0,
                -1.0, -1.0, 0.0, 0.0,
                 1.0,  1.0, 1.0, 1.0,
                -1.0,  1.0, 0.0, 1.0,
            ],
            dtype=np.float32,
        )
        vbo = ctx.buffer(quad.tobytes())
        self._quad_vbo = vbo
        self.quad_vao = ctx.vertex_array(self.prog, [(vbo, "2f 2f", "in_pos", "in_uv")])

    def release(self) -> None:
        self.left.release()
        self.right.release()
        self.victim_cam.release()
        for obj in (self.quad_vao, self._quad_vbo, self.prog):
            try:
                obj.release()
            except Exception:
                pass

    def _render_one(
        self,
        cam: _SingleFisheyeCam,
        renderer: PBRRenderer,
        cam_pos: np.ndarray,
        cam_rot_world: np.ndarray,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray],
        led_dir: tuple[np.ndarray, np.ndarray],
        lighting: LightingSettings,
        params: FisheyeParams,
    ) -> None:
        # 1. Render only cubemap faces that overlap the fisheye cone (wider for rectangular corners)
        cam_fwd = cam_rot_world[:, 2]
        pad_deg = 56.0 if params.circular_mask else 75.0
        min_cos = math.cos(math.radians(min(179.0, params.fov_deg * 0.5 + pad_deg)))
        for i, (fwd, up) in enumerate(_CUBE_FACES):
            if float(np.dot(fwd, cam_fwd)) < min_cos:
                continue
            view = mat4_look_at(cam_pos, cam_pos + fwd, up)
            vp = self.cube_proj @ view
            renderer.render_scene(
                fbo=cam.cube_fbos[i],
                viewport=(0, 0, cam.cube_size, cam.cube_size),
                vp_matrix=vp,
                cam_pos=cam_pos,
                robot_model=robot_model,
                led_pos=led_pos,
                led_dir=led_dir,
                lighting=lighting,
                include_robot=False,
                shadow_taps=5,
            )

        # 2. Project cubemap through Kannala-Brandt fisheye shader
        cam.out_fbo.use()
        self.ctx.viewport = (0, 0, cam.out_width, cam.out_height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        cam.cubemap.use(location=0)
        self.prog["u_cubemap"].value = 0
        self.prog["u_cam_rot"].write(
            np.ascontiguousarray(cam_rot_world.T, dtype=np.float32).tobytes()
        )
        self.prog["u_fov_deg"].value = float(params.fov_deg)
        self.prog["u_k1"].value = float(params.k1)
        self.prog["u_k2"].value = float(params.k2)
        self.prog["u_k3"].value = float(params.k3)
        self.prog["u_k4"].value = float(params.k4)
        self.prog["u_center"].value = (float(params.cx_norm), float(params.cy_norm))
        self.prog["u_circular_mask"].value = 1 if params.circular_mask else 0
        sensor_aspect = cam.out_width / max(float(cam.out_height), 1.0)
        self.prog["u_aspect_scale"].value = (sensor_aspect * float(params.aspect_ratio), 1.0)
        self.quad_vao.render()
        if self.ctx.screen is not None:
            self.ctx.screen.use()

    def render(
        self,
        renderer: PBRRenderer,
        left_pos: np.ndarray,
        left_rot: np.ndarray,
        right_pos: np.ndarray,
        right_rot: np.ndarray,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray],
        led_dir: tuple[np.ndarray, np.ndarray],
        lighting: LightingSettings,
        params: FisheyeParams,
    ) -> None:
        self._render_one(
            self.left, renderer, left_pos, left_rot, robot_model, led_pos, led_dir, lighting, params
        )
        self._render_one(
            self.right, renderer, right_pos, right_rot, robot_model, led_pos, led_dir, lighting, params
        )

    def render_victim_pose(
        self,
        renderer: PBRRenderer,
        cam_pos: np.ndarray,
        cam_rot: np.ndarray,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray],
        led_dir: tuple[np.ndarray, np.ndarray],
        lighting: LightingSettings,
        params: FisheyeParams,
    ) -> None:
        self._render_one(
            self.victim_cam, renderer, cam_pos, cam_rot, robot_model, led_pos, led_dir, lighting, params
        )


def _eval_kb(theta: float, p: FisheyeParams) -> float:
    t2 = theta * theta
    return theta * (1.0 + t2 * (p.k1 + t2 * (p.k2 + t2 * (p.k3 + t2 * p.k4))))


def project_world_point_fisheye(
    world_pt: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot_world: np.ndarray,
    params: FisheyeParams,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    """Project a 3D world point into (x, y) top-down pixel coordinates via Kannala-Brandt."""
    d = world_pt - cam_pos
    local = cam_rot_world.T @ d
    norm = float(np.linalg.norm(local))
    if norm < 1e-6:
        return None
    theta = math.acos(max(-1.0, min(1.0, float(local[2]) / norm)))
    theta_max = math.radians(max(60.0, min(210.0, params.fov_deg)) * 0.5)
    if theta > theta_max:
        return None
    theta_d_max = max(_eval_kb(theta_max, params), 0.001)
    r = _eval_kb(theta, params) / theta_d_max
    r_xy = math.hypot(float(local[0]), float(local[1]))
    if r_xy > 1e-6:
        px = r * (float(local[0]) / r_xy)
        py = r * (float(local[1]) / r_xy)
    else:
        px, py = 0.0, 0.0
    sensor_aspect = width / max(float(height), 1.0)
    ax = sensor_aspect * float(params.aspect_ratio)
    u_gl = float(params.cx_norm) + (px / max(ax, 1e-4)) * 0.5
    v_gl = float(params.cy_norm) + py * 0.5
    return u_gl * width, (1.0 - v_gl) * height


def project_victim_bbox_fisheye(
    v_pos: np.ndarray,
    r_wall: np.ndarray,
    radius_m: float,
    cam_pos: np.ndarray,
    cam_rot_world: np.ndarray,
    params: FisheyeParams,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Project a victim's 3D wall circle into an image-space (x0, y0, x1, y1) bbox."""
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pts: list[tuple[float, float]] = []
    for i in range(8):
        ang = i * (math.pi * 0.25)
        wpt = v_pos + r_wall * (math.cos(ang) * radius_m) + up_w * (math.sin(ang) * radius_m)
        uv = project_world_point_fisheye(wpt, cam_pos, cam_rot_world, params, width, height)
        if uv is not None:
            pts.append(uv)
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))))
    y1 = min(height, int(math.ceil(max(ys))))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    return (x0, y0, x1, y1)
