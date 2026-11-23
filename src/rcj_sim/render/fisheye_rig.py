"""Dual 160-degree Kannala-Brandt fisheye camera rig with precomputed RGBA16F LUT & async PBO."""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
import json
import math
from pathlib import Path
import moderngl
import numpy as np
from OpenGL import GL as gl
from ..core.math3d import mat4_look_at, mat4_perspective
from .pbr_renderer import LightingSettings, PBRRenderer
from .shaders import load_shader

FISHEYE_VERT = load_shader("fisheye.vert")
FISHEYE_FRAG = load_shader("fisheye.frag")

# OpenGL cubemap face directions and up vectors matching samplerCube orientation
_CUBE_FACES = [
    (np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),   # +X
    (np.array([-1.0, 0.0, 0.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),  # -X
    (np.array([0.0, 1.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)),    # +Y
    (np.array([0.0, -1.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, -1.0], dtype=np.float32)),  # -Y
    (np.array([0.0, 0.0, 1.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),   # +Z
    (np.array([0.0, 0.0, -1.0], dtype=np.float32), np.array([0.0, -1.0, 0.0], dtype=np.float32)),  # -Z
]

# Exact half-diagonal angle of a 90x90 degree cubemap face is atan(sqrt(2)) = 54.7356 deg
_CUBE_FACE_HALF_DIAG_DEG = 55.0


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

    def lut_key(self, width: int, height: int) -> tuple:
        return (
            int(width),
            int(height),
            float(self.fov_deg),
            float(self.k1),
            float(self.k2),
            float(self.k3),
            float(self.k4),
            float(self.cx_norm),
            float(self.cy_norm),
            float(self.aspect_ratio),
            bool(self.circular_mask),
        )

    def theta_d_max(self) -> float:
        """Distorted ray angle (rad) at normalized radius 1, exactly as ``_build_fisheye_lut`` samples it."""
        theta_max = math.radians(max(60.0, min(210.0, float(self.fov_deg))) * 0.5)
        t2 = theta_max * theta_max
        poly = 1.0 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4)))
        return max(theta_max * poly, 0.001)

    def focal_norm(self, aspect: float = 4.0 / 3.0) -> tuple[float, float]:
        """Return ``(fx_norm, fy_norm)`` (focal length / width, focal length / height).

        Uses the calibrated ``fx_norm``/``fy_norm`` when set. Otherwise it derives the focal length that matches the
        simulated lens: the LUT maps ``r = pixel_distance / (height / 2)`` to ``theta_d = r * theta_d_max``, so
        ``f_px = (height / 2) / theta_d_max`` (a pinhole ``tan(fov/2)`` formula would be ~3x too small for a fisheye).
        """
        if self.fx_norm > 0.0 and self.fy_norm > 0.0:
            return float(self.fx_norm), float(self.fy_norm)
        fy_n = 0.5 / self.theta_d_max()
        fx_n = fy_n / max(float(aspect), 1e-3) / max(float(self.aspect_ratio), 1e-3)
        return fx_n, fy_n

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
        fx_n, fy_n = self.focal_norm(width / max(float(height), 1.0))
        fx_px = fx_n * width
        fy_px = fy_n * height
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


def _build_fisheye_lut(width: int, height: int, params: FisheyeParams) -> tuple[np.ndarray, float]:
    """Precompute Kannala-Brandt (local_ray.xyz, vignette/mask) RGBA16F LUT and max ray angle (deg)."""
    u = (np.arange(width, dtype=np.float32) + 0.5) / float(max(width, 1))
    v = (np.arange(height, dtype=np.float32) + 0.5) / float(max(height, 1))
    uu, vv = np.meshgrid(u, v)

    sensor_aspect = float(width) / max(float(height), 1.0)
    px = (uu - float(params.cx_norm)) * 2.0 * (sensor_aspect * float(params.aspect_ratio))
    py = (vv - float(params.cy_norm)) * 2.0
    r = np.hypot(px, py)

    k1, k2, k3, k4 = float(params.k1), float(params.k2), float(params.k3), float(params.k4)
    theta_max = math.radians(max(60.0, min(210.0, float(params.fov_deg))) * 0.5)
    t2_max = theta_max * theta_max
    theta_d_max = theta_max * (1.0 + t2_max * (k1 + t2_max * (k2 + t2_max * (k3 + t2_max * k4))))
    theta_d = r * max(theta_d_max, 0.001)

    # Vectorized 5-iteration Newton-Raphson inversion of Kannala-Brandt polynomial
    theta = np.clip(theta_d, 0.0, 1.57)
    for _ in range(5):
        t2 = theta * theta
        f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
        df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + 9.0 * t2 * k4)))
        denom = np.where(df >= 0.0, np.maximum(df, 0.05), np.minimum(df, -0.05))
        theta = np.clip(theta - f / denom, 0.0, 2.0)

    masked = params.circular_mask and (theta > theta_max)
    theta_clamped = np.minimum(theta, 1.70)

    if params.circular_mask:
        max_theta_deg = math.degrees(min(theta_max, 1.70))
    else:
        max_theta_deg = float(math.degrees(float(theta_clamped.max())))

    inv_r = np.where(r > 1e-5, 1.0 / np.maximum(r, 1e-5), 0.0)
    dir_x = px * inv_r
    dir_y = py * inv_r
    s = np.sin(theta_clamped)
    c = np.cos(theta_clamped)

    vig = 1.0 - 0.22 * np.power(theta_clamped / max(theta_max, 0.01), 2.5)
    if params.circular_mask:
        # smoothstep(theta_max + 0.02, theta_max, theta)
        t_edge = np.clip((theta - (theta_max + 0.02)) / (-0.02), 0.0, 1.0)
        edge = t_edge * t_edge * (3.0 - 2.0 * t_edge)
        # Encode barrel mask as -(1.0 + (1.0 - edge)) <= -1.0 so shader distinguishes it cleanly
        alpha = np.where(masked, -(1.0 + (1.0 - edge)), vig)
    else:
        alpha = vig

    lut = np.empty((height, width, 4), dtype=np.float16)
    lut[..., 0] = (dir_x * s).astype(np.float16)
    lut[..., 1] = (dir_y * s).astype(np.float16)
    lut[..., 2] = c.astype(np.float16)
    lut[..., 3] = alpha.astype(np.float16)
    return lut, max_theta_deg


def calibrate_fisheye_from_checkerboards(
    image_dir: Path,
    cols: int,
    rows: int,
    square_size_m: float,
    params: FisheyeParams,
) -> dict[str, float | int]:
    """Run cv2.fisheye.calibrate on a folder of checkerboard images and update params.

    Delegates to :func:`rcj_sim.hardware.calibration.calibrate` (same flags, corner refinement and FOV formula as this
    function always had). Difference: images of mixed sizes now raise ``ValueError`` instead of silently using the last
    image's size. The new solution sanity checks of ``calibrate`` are off here (``sanity=False``), as before.
    """
    from ..hardware.calibration import Board, calibrate

    res = calibrate(Path(image_dir), Board(int(cols), int(rows), float(square_size_m) * 1000.0), "fisheye", max_rms_px=None, sanity=False)
    w, h = res.image_size
    k = res.K
    params.k1, params.k2, params.k3, params.k4 = res.D
    params.cx_norm = k[0][2] / max(float(w), 1.0)
    params.cy_norm = k[1][2] / max(float(h), 1.0)
    params.fx_norm = k[0][0] / max(float(w), 1.0)
    params.fy_norm = k[1][1] / max(float(h), 1.0)
    params.aspect_ratio = k[0][0] / max(k[1][1], 1.0)
    params.fov_deg = res.fov_deg
    return {"rms": res.rms_px, "used": res.used, "total": res.total, "width": int(w), "height": int(h)}


class AsyncPBOReader:
    """Double-buffered OpenGL Pixel Buffer Object reader for non-blocking FBO readback."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self._nbytes = self.width * self.height * 4
        ids = gl.glGenBuffers(2)
        self._pbos = [int(ids[0]), int(ids[1])]
        for pbo in self._pbos:
            gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, pbo)
            gl.glBufferData(gl.GL_PIXEL_PACK_BUFFER, self._nbytes, None, gl.GL_STREAM_READ)
        gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0)
        self._write_idx = 0
        self._primed = False
        self._staging = np.empty((self.height, self.width, 4), dtype=np.uint8)

    def read_bgr(self, fbo: moderngl.Framebuffer) -> tuple[np.ndarray | None, bool]:
        """Enqueue async DMA readback from fbo and return the previous frame's BGR image."""
        write_pbo = self._pbos[self._write_idx]
        read_pbo = self._pbos[1 - self._write_idx]

        # 1. Start non-blocking pack into write_pbo
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, int(fbo.glo))
        gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, write_pbo)
        gl.glReadPixels(
            0, 0, self.width, self.height, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, ctypes.c_void_p(0)
        )

        # 2. Fetch previous frame from read_pbo (already completed on GPU)
        bgr: np.ndarray | None = None
        valid = False
        if self._primed:
            gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, read_pbo)
            gl.glGetBufferSubData(gl.GL_PIXEL_PACK_BUFFER, 0, self._nbytes, self._staging)
            bgr = np.ascontiguousarray(self._staging[::-1, :, 2::-1])
            valid = True

        gl.glBindBuffer(gl.GL_PIXEL_PACK_BUFFER, 0)
        gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, 0)

        self._primed = True
        self._write_idx = 1 - self._write_idx
        return bgr, valid

    def release(self) -> None:
        if self._pbos:
            try:
                gl.glDeleteBuffers(len(self._pbos), (gl.GLuint * len(self._pbos))(*self._pbos))
            except Exception:
                pass
            self._pbos.clear()


def _drain_gl_errors() -> None:
    """Clear stale GL errors left by moderngl calls so PyOpenGL's per-call glGetError check does not blame them on us."""
    for _ in range(32):
        if gl.glGetError() == gl.GL_NO_ERROR:
            break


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
        _drain_gl_errors()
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

        # Lazy HDR cubemap & output FBOs (created only when fisheye HDR bloom is active)
        self.hdr_cubemap: moderngl.TextureCube | None = None
        self.hdr_cube_fbos: list[moderngl.Framebuffer] = []
        self.out_hdr_tex: moderngl.Texture | None = None
        self.out_hdr_fbo: moderngl.Framebuffer | None = None

    def ensure_hdr(self, ctx: moderngl.Context) -> None:
        if self.out_hdr_fbo is not None:
            return
        self.hdr_cubemap = ctx.texture_cube((self.cube_size, self.cube_size), 4, dtype="f2")
        self.hdr_cubemap.filter = (moderngl.LINEAR, moderngl.LINEAR)
        _drain_gl_errors()
        fbo_ids = gl.glGenFramebuffers(6)
        self.hdr_cube_fbos = []
        for i in range(6):
            fbo_id = int(fbo_ids[i])
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo_id)
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER,
                gl.GL_COLOR_ATTACHMENT0,
                gl.GL_TEXTURE_CUBE_MAP_POSITIVE_X + i,
                self.hdr_cubemap.glo,
                0,
            )
            gl.glFramebufferRenderbuffer(
                gl.GL_FRAMEBUFFER,
                gl.GL_DEPTH_ATTACHMENT,
                gl.GL_RENDERBUFFER,
                self.cube_depth.glo,
            )
            self.hdr_cube_fbos.append(ctx.detect_framebuffer(fbo_id))
            while gl.glGetError() != gl.GL_NO_ERROR:
                pass
        if ctx.screen is not None:
            ctx.screen.use()
        self.out_hdr_tex = ctx.texture((self.out_width, self.out_height), 4, dtype="f2")
        self.out_hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.out_hdr_tex.repeat_x = False
        self.out_hdr_tex.repeat_y = False
        self.out_hdr_fbo = ctx.framebuffer(color_attachments=[self.out_hdr_tex])

    def release(self) -> None:
        hdr_ids = [int(f.glo) for f in self.hdr_cube_fbos if getattr(f, "glo", 0)]
        if hdr_ids:
            try:
                gl.glDeleteFramebuffers(len(hdr_ids), (gl.GLuint * len(hdr_ids))(*hdr_ids))
            except Exception:
                pass
        self.hdr_cube_fbos.clear()
        for obj in (self.hdr_cubemap, self.out_hdr_tex, self.out_hdr_fbo):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self.hdr_cubemap = self.out_hdr_tex = self.out_hdr_fbo = None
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

        self.prog = ctx.program(
            vertex_shader=load_shader("fisheye.vert"),
            fragment_shader=load_shader("fisheye.frag"),
        )
        self.prog["u_cubemap"].value = 0
        self.prog["u_ray_lut"].value = 1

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

        # Precomputed RGBA16F Kannala-Brandt LUT texture cache
        self._lut_key: tuple | None = None
        self._lut_tex: moderngl.Texture | None = None
        self._lut_max_theta_deg: float = 97.5

        # Optional lazy double-buffered PBO readers per camera side
        self._pbo_readers: dict[str, AsyncPBOReader] = {}

    def _ensure_lut(self, width: int, height: int, params: FisheyeParams) -> tuple[moderngl.Texture, float]:
        key = params.lut_key(width, height)
        if self._lut_tex is not None and self._lut_key == key:
            return self._lut_tex, self._lut_max_theta_deg

        lut_data, max_theta_deg = _build_fisheye_lut(width, height, params)
        if self._lut_tex is not None and self._lut_tex.size == (width, height):
            self._lut_tex.write(lut_data.tobytes())
        else:
            if self._lut_tex is not None:
                try:
                    self._lut_tex.release()
                except Exception:
                    pass
            tex = self.ctx.texture((width, height), 4, lut_data.tobytes(), dtype="f2")
            tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
            tex.repeat_x = False
            tex.repeat_y = False
            self._lut_tex = tex

        self._lut_key = key
        self._lut_max_theta_deg = max_theta_deg
        return self._lut_tex, max_theta_deg

    def read_bgr_async(self, side: str = "left") -> tuple[np.ndarray | None, bool]:
        """Non-blocking double-buffered PBO readback for 'left', 'right', or 'victim' camera."""
        cam = self.left if side == "left" else (self.right if side == "right" else self.victim_cam)
        reader = self._pbo_readers.get(side)
        if reader is None:
            reader = AsyncPBOReader(cam.out_width, cam.out_height)
            self._pbo_readers[side] = reader
        return reader.read_bgr(cam.out_fbo)

    def release(self) -> None:
        for reader in self._pbo_readers.values():
            reader.release()
        self._pbo_readers.clear()
        if self._lut_tex is not None:
            try:
                self._lut_tex.release()
            except Exception:
                pass
            self._lut_tex = None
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
        lut_tex, max_theta_deg = self._ensure_lut(cam.out_width, cam.out_height, params)
        from .pbr_renderer import resolve_render_flags

        flags = resolve_render_flags(lighting, "fisheye")
        use_hdr = flags.hdr_bloom
        if use_hdr:
            cam.ensure_hdr(self.ctx)
            cube_fbos = cam.hdr_cube_fbos
            cubemap = cam.hdr_cubemap
            proj_fbo = cam.out_hdr_fbo
        else:
            cube_fbos = cam.cube_fbos
            cubemap = cam.cubemap
            proj_fbo = cam.out_fbo

        # 1. Tighter cubemap face culling using actual LUT max ray angle + exact 55 deg face half-diagonal
        cam_fwd = cam_rot_world[:, 2]
        min_cos = math.cos(math.radians(min(179.0, max_theta_deg + _CUBE_FACE_HALF_DIAG_DEG)))
        for i, (fwd, up) in enumerate(_CUBE_FACES):
            if float(np.dot(fwd, cam_fwd)) < min_cos:
                continue
            view = mat4_look_at(cam_pos, cam_pos + fwd, up)
            vp = self.cube_proj @ view
            renderer.render_scene(
                fbo=cube_fbos[i],
                viewport=(0, 0, cam.cube_size, cam.cube_size),
                vp_matrix=vp,
                cam_pos=cam_pos,
                robot_model=robot_model,
                led_pos=led_pos,
                led_dir=led_dir,
                lighting=lighting,
                include_robot=False,
                render_target="fisheye",
                hdr_output=use_hdr,
            )

        # 2. Project cubemap via precomputed RGBA16F Kannala-Brandt LUT (single fetch per pixel)
        assert proj_fbo is not None and cubemap is not None
        proj_fbo.use()
        self.ctx.viewport = (0, 0, cam.out_width, cam.out_height)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        cubemap.use(location=0)
        lut_tex.use(location=1)
        self.prog["u_cam_rot"].write(
            np.ascontiguousarray(cam_rot_world.T, dtype=np.float32).tobytes()
        )
        self.quad_vao.render()
        if use_hdr and cam.out_hdr_tex is not None:
            renderer.post_process_hdr(
                cam.out_hdr_tex, cam.out_fbo, cam.out_width, cam.out_height, lighting.bloom_intensity
            )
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


# Largest ray angle (rad) ``_build_fisheye_lut`` ever renders: it clamps theta to this value.
LUT_THETA_CLAMP = 1.70


def fisheye_render_theta_limit(params: FisheyeParams) -> float:
    """Largest ray angle (rad) that the rendered fisheye image really shows, matching ``_build_fisheye_lut``.

    The LUT normalizes the radius by ``fov_deg / 2`` but, without ``circular_mask``, keeps rendering rays past it
    (towards the left and right image edges, where the normalized radius exceeds 1) up to ``LUT_THETA_CLAMP``.
    With ``circular_mask`` rays past ``fov_deg / 2`` are masked. The result also stops at the last angle where the
    Kannala-Brandt polynomial is still monotonic, because past it the LUT inversion no longer maps one-to-one.
    """
    theta_max = math.radians(max(60.0, min(210.0, float(params.fov_deg))) * 0.5)
    limit = min(theta_max, LUT_THETA_CLAMP) if params.circular_mask else LUT_THETA_CLAMP
    ts = np.linspace(0.0, limit, 1024)
    t2 = ts * ts
    k1, k2, k3, k4 = float(params.k1), float(params.k2), float(params.k3), float(params.k4)
    d = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + 9.0 * t2 * k4)))
    bad = np.flatnonzero(d <= 1e-3)
    if bad.size:
        limit = float(ts[max(int(bad[0]) - 1, 0)])
    return limit


def project_world_point_fisheye(
    world_pt: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot_world: np.ndarray,
    params: FisheyeParams,
    width: int,
    height: int,
    *,
    clamp_fov: bool = False,
    theta_limit: float | None = None,
) -> tuple[float, float] | None:
    """Project a 3D world point into (x, y) top-down pixel coordinates via Kannala-Brandt.

    Rays up to ``theta_limit`` are projected (default: :func:`fisheye_render_theta_limit`, i.e. what the renderer
    shows, which can be past ``fov_deg / 2``); farther rays give None. ``clamp_fov=True`` keeps the old behaviour
    of clamping forward rays onto the ``fov_deg / 2`` rim.
    """
    d = world_pt - cam_pos
    local = cam_rot_world.T @ d
    norm = float(np.linalg.norm(local))
    if norm < 1e-6:
        return None
    theta = math.acos(max(-1.0, min(1.0, float(local[2]) / norm)))
    theta_max = math.radians(max(60.0, min(210.0, params.fov_deg)) * 0.5)
    if clamp_fov:
        if theta > theta_max:
            if local[2] <= 0.0:
                return None
            theta = theta_max
    else:
        if theta > (fisheye_render_theta_limit(params) if theta_limit is None else theta_limit):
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
    *,
    min_visible: float = 0.5,
    min_px: int = 6,
) -> tuple[int, int, int, int] | None:
    """Project a wall circle of ``radius_m`` (the visible target, see ``victim_gt``) into a pixel bbox.

    The rim is sampled with 32 points. Points past the angle the renderer shows (``fisheye_render_theta_limit``) are dropped (not clamped onto the rim, which
    inflated boxes) and the box is None unless at least ``min_visible`` of the rim lands inside the image.
    """
    up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    n = 32
    pts: list[tuple[float, float]] = []
    inside = 0
    limit = fisheye_render_theta_limit(params)
    for i in range(n):
        ang = i * (2.0 * math.pi / n)
        wpt = v_pos + r_wall * (math.cos(ang) * radius_m) + up_w * (math.sin(ang) * radius_m)
        uv = project_world_point_fisheye(wpt, cam_pos, cam_rot_world, params, width, height, theta_limit=limit)
        if uv is None:
            continue
        pts.append(uv)
        if 0.0 <= uv[0] <= width and 0.0 <= uv[1] <= height:
            inside += 1
    if len(pts) < 3 or inside < min_visible * n:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))))
    y1 = min(height, int(math.ceil(max(ys))))
    if x1 - x0 < min_px or y1 - y0 < min_px:
        return None
    return (x0, y0, x1, y1)
