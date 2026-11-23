"""ModernGL PBR renderer with PCF soft shadows, GPU instancing, and batched lighting."""

from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Literal
import moderngl
import numpy as np
from ..core.math3d import kelvin_to_rgb, mat4_identity, mat4_look_at, mat4_ortho, mat4_perspective, mat4_scale, mat4_translate, to_gl
from .mesh_builder import MeshData
from .shaders import (
    LED_SHADOW_MAP_SIZE,
    MAX_OVERHEAD_LIGHTS,
    SHADOW_MAP_SIZE,
    load_shader,
)
from .textures import PBRTextureSet

# Backward-compatible shader source exports
SHADOW_VERT = load_shader("shadow.vert")
SHADOW_FRAG = load_shader("shadow.frag")
PBR_VERT = load_shader("pbr.vert")
PBR_FRAG = load_shader(
    "pbr.frag",
    {
        "MAX_DIFFUSERS": MAX_OVERHEAD_LIGHTS,
        "SHADOW_MAP_SIZE": f"{float(SHADOW_MAP_SIZE):.1f}",
        "LED_SHADOW_MAP_SIZE": f"{float(LED_SHADOW_MAP_SIZE):.1f}",
    },
)
DIFFUSER_VERT = load_shader("diffuser.vert")
DIFFUSER_FRAG = load_shader("diffuser.frag")
LINE_VERT = load_shader("line.vert")
LINE_FRAG = load_shader("line.frag")

_IDENTITY_MAT3_BYTES = to_gl(np.eye(3, dtype=np.float32))


def _normal_mat_bytes(model: np.ndarray) -> bytes:
    """Compute column-major float32 mat3 normal matrix bytes for a 4x4 model matrix."""
    m3 = model[:3, :3]
    # Fast path for identity or rigid (orthonormal) transforms
    if np.allclose(m3, np.eye(3, dtype=np.float32), atol=1e-6):
        return _IDENTITY_MAT3_BYTES
    # Check if m3 is orthonormal (rigid body transform)
    gram = m3.T @ m3
    if np.allclose(gram, np.eye(3, dtype=np.float32), atol=1e-4):
        return to_gl(m3)
    return to_gl(np.linalg.inv(m3).T)


def _build_box_shadow_proxy(mesh: MeshData) -> tuple[np.ndarray, np.ndarray]:
    """Build a 12-triangle axis-aligned bounding box proxy for fast shadow map passes."""
    pts = mesh.vertices[:, :3]
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    x0, y0, z0 = float(mn[0]), float(mn[1]), float(mn[2])
    x1, y1, z1 = float(mx[0]), float(mx[1]), float(mx[2])
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    inds = np.array(
        [
            4, 5, 6, 4, 6, 7,  # +Z
            1, 0, 3, 1, 3, 2,  # -Z
            5, 1, 2, 5, 2, 6,  # +X
            0, 4, 7, 0, 7, 3,  # -X
            7, 6, 2, 7, 2, 3,  # +Y
            0, 1, 5, 0, 5, 4,  # -Y
        ],
        dtype=np.uint32,
    )
    return verts, inds


@dataclass
class OverheadLight:
    enabled: bool = True
    intensity: float = 3.2
    height: float = 1.65
    offset_x: float = 0.0
    offset_z: float = 0.0
    size: float = 1.05
    kelvin: float = 5200.0


QualityPreset = Literal["fast", "high", "ultra_rt", "custom"]

_FLOOR_TYPE_ID = {"white": 0, "black": 1, "silver": 2, "blue": 3, "red": 4, "ramp": 5}


@dataclass(frozen=True)
class RenderQualityFlags:
    rt_reflections: bool
    rt_soft_shadows_gi: bool
    hdr_bloom: bool
    material_detail: bool
    shadow_taps: int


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
    raytraced_fx: bool = True
    arena_quality: QualityPreset = "ultra_rt"
    fisheye_quality: QualityPreset = "high"
    rt_reflections: bool = True
    rt_soft_shadows_gi: bool = True
    hdr_bloom: bool = True
    bloom_intensity: float = 0.28
    material_detail: bool = True


def resolve_render_flags(
    lighting: LightingSettings,
    target: Literal["arena", "fisheye"] = "arena",
) -> RenderQualityFlags:
    """Resolve effective per-target raytracing, bloom, material, and shadow tap settings."""
    preset = lighting.arena_quality if target == "arena" else lighting.fisheye_quality
    rt_master = bool(lighting.raytraced_fx)
    if preset == "fast":
        return RenderQualityFlags(
            rt_reflections=False,
            rt_soft_shadows_gi=False,
            hdr_bloom=False,
            material_detail=False,
            shadow_taps=4 if target == "arena" else 3,
        )
    if preset == "high":
        return RenderQualityFlags(
            rt_reflections=rt_master,
            rt_soft_shadows_gi=False,
            hdr_bloom=(bool(lighting.hdr_bloom) and target == "arena"),
            material_detail=True,
            shadow_taps=8 if target == "arena" else 5,
        )
    if preset == "ultra_rt":
        return RenderQualityFlags(
            rt_reflections=rt_master,
            rt_soft_shadows_gi=rt_master,
            hdr_bloom=bool(lighting.hdr_bloom),
            material_detail=True,
            shadow_taps=16 if target == "arena" else 5,
        )
    # "custom"
    return RenderQualityFlags(
        rt_reflections=rt_master and bool(lighting.rt_reflections),
        rt_soft_shadows_gi=rt_master and bool(lighting.rt_soft_shadows_gi),
        hdr_bloom=bool(lighting.hdr_bloom),
        material_detail=bool(lighting.material_detail),
        shadow_taps=16 if target == "arena" else 5,
    )


@dataclass
class GPUMaterial:
    albedo: moderngl.Texture
    roughness: moderngl.Texture
    normal: moderngl.Texture
    metallic: float = 0.0
    _owner_registry: set[moderngl.Texture] | None = field(default=None, repr=False, compare=False)

    def release(self) -> None:
        for tex in (self.albedo, self.roughness, self.normal):
            if self._owner_registry is not None:
                self._owner_registry.discard(tex)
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
    normal_mat_bytes: bytes = field(default_factory=lambda: _IDENTITY_MAT3_BYTES)

    def release(self) -> None:
        for obj in (self.vao, self.shadow_vao, self.vbo, self.ibo):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass


@dataclass
class GPUInstancedDrawItem:
    vao: moderngl.VertexArray
    shadow_vao: moderngl.VertexArray
    material: GPUMaterial
    instance_count: int
    model_matrix: np.ndarray
    model_bytes: bytes
    normal_mat_bytes: bytes
    vbo: moderngl.Buffer | None = None
    ibo: moderngl.Buffer | None = None
    inst_vbo: moderngl.Buffer | None = None
    shadow_vbo: moderngl.Buffer | None = None
    shadow_ibo: moderngl.Buffer | None = None

    def release(self) -> None:
        for obj in (
            self.vao,
            self.shadow_vao,
            self.vbo,
            self.ibo,
            self.inst_vbo,
            self.shadow_vbo,
            self.shadow_ibo,
        ):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass


class PBRRenderer:
    """Manages ModernGL PBR programs, shadow map FBOs, GPU instancing, and scene draw items."""

    def __init__(self, ctx: moderngl.Context, maze_extent_m: float) -> None:
        self.ctx = ctx
        frag_defines = {
            "MAX_DIFFUSERS": MAX_OVERHEAD_LIGHTS,
            "SHADOW_MAP_SIZE": f"{float(SHADOW_MAP_SIZE):.1f}",
            "LED_SHADOW_MAP_SIZE": f"{float(LED_SHADOW_MAP_SIZE):.1f}",
        }
        pbr_frag_src = load_shader("pbr.frag", frag_defines)

        self.pbr_prog = ctx.program(
            vertex_shader=load_shader("pbr.vert"),
            fragment_shader=pbr_frag_src,
        )
        self.pbr_inst_prog = ctx.program(
            vertex_shader=load_shader("pbr.vert", {"INSTANCED": 1}),
            fragment_shader=pbr_frag_src,
        )
        self.shadow_prog = ctx.program(
            vertex_shader=load_shader("shadow.vert"),
            fragment_shader=load_shader("shadow.frag"),
        )
        self.shadow_inst_prog = ctx.program(
            vertex_shader=load_shader("shadow.vert", {"INSTANCED": 1}),
            fragment_shader=load_shader("shadow.frag"),
        )
        self.diffuser_prog = ctx.program(
            vertex_shader=load_shader("diffuser.vert"),
            fragment_shader=load_shader("diffuser.frag"),
        )

        # Static sampler unit bindings (set once)
        for prog in (self.pbr_prog, self.pbr_inst_prog):
            prog["u_albedo_map"].value = 0
            prog["u_roughness_map"].value = 1
            prog["u_normal_map"].value = 2
            prog["u_shadow_map"].value = 3
            prog["u_led_shadow_map"].value = (4, 5)
            if "u_maze_grid" in prog:
                prog["u_maze_grid"].value = 6

        # Default 1x1 maze grid texture (replaced by set_maze_grid() on scene upload)
        self.maze_grid_tex = ctx.texture((1, 1), 4, b"\x00\x00\x00\x00")
        self.maze_grid_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._maze_dims: tuple[int, int] = (0, 0)
        self._maze_tile_size: float = 0.30
        self._maze_wall_h: float = 0.15
        self._post: PostProcessor | None = None

        # Unit box VAO for visible overhead softbox diffuser fixtures
        self._fixture_vbo, self._fixture_vao = self._build_unit_box_vao()

        # 2048x2048 PCF shadow map for primary overhead diffuser
        self.shadow_tex = ctx.depth_texture((SHADOW_MAP_SIZE, SHADOW_MAP_SIZE))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)

        # 384x384 shadow maps for Left & Right robot LEDs (fast & crisp for local cones)
        self.led_shadow_tex: list[moderngl.Texture] = []
        self.led_shadow_fbo: list[moderngl.Framebuffer] = []
        for _ in range(2):
            tex = ctx.depth_texture((LED_SHADOW_MAP_SIZE, LED_SHADOW_MAP_SIZE))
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
        self.instanced_static_items: list[GPUInstancedDrawItem] = []
        self.robot_items: list[GPUDrawItem] = []
        self._textures_to_release: set[moderngl.Texture] = set()

        # Reusable preallocated uniform upload buffers (avoids per-call NumPy allocations)
        self._d_pos = np.zeros((MAX_OVERHEAD_LIGHTS, 3), dtype=np.float32)
        self._d_size = np.ones((MAX_OVERHEAD_LIGHTS,), dtype=np.float32)
        self._d_col = np.zeros((MAX_OVERHEAD_LIGHTS, 3), dtype=np.float32)
        self._d_int = np.zeros((MAX_OVERHEAD_LIGHTS,), dtype=np.float32)
        self._led_pos_arr = np.zeros((2, 3), dtype=np.float32)
        self._led_dir_arr = np.zeros((2, 3), dtype=np.float32)
        self._led_bright_arr = np.zeros((2,), dtype=np.float32)
        self._cached_active_diffusers: list[OverheadLight] = []

        # Dirty-hash caches for batched lighting uniforms & static overhead shadow map
        self._last_lighting_key: tuple | None = None
        self._last_led_pose_bytes: bytes | None = None
        self._last_light_vp_uploaded: bytes | None = None
        self._last_led_vp_uploaded: bytes | None = None
        self._shadow_cache_epoch: int = 0
        self._last_overhead_shadow_key: tuple | None = None

    def _build_unit_box_vao(self) -> tuple[moderngl.Buffer, moderngl.VertexArray]:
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
        vao = self.ctx.vertex_array(self.diffuser_prog, [(vbo, "3f 3f", "in_pos", "in_normal")])
        return vbo, vao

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

        self._textures_to_release.update((alb, rgh, nrm))
        return GPUMaterial(
            albedo=alb,
            roughness=rgh,
            normal=nrm,
            metallic=metallic,
            _owner_registry=self._textures_to_release,
        )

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
            normal_mat_bytes=_normal_mat_bytes(m),
        )

    def create_instanced_draw_item(
        self,
        mesh: MeshData,
        instances: np.ndarray,
        material: GPUMaterial,
        model_matrix: np.ndarray | None = None,
        use_box_shadow_proxy: bool = True,
    ) -> GPUInstancedDrawItem | None:
        """Create an instanced draw item (1 template mesh + (N, 4) float32 (x, y, z, scale_y))."""
        inst_arr = np.ascontiguousarray(instances, dtype=np.float32)
        if len(mesh.indices) == 0 or len(inst_arr) == 0:
            return None
        vbo = self.ctx.buffer(mesh.vertices.tobytes())
        ibo = self.ctx.buffer(mesh.indices.tobytes())
        inst_vbo = self.ctx.buffer(inst_arr.tobytes())

        vao = self.ctx.vertex_array(
            self.pbr_inst_prog,
            [
                (vbo, "3f 3f 2f 3f", "in_pos", "in_normal", "in_uv", "in_tangent"),
                (inst_vbo, "4f/i", "in_inst"),
            ],
            index_buffer=ibo,
        )

        if use_box_shadow_proxy:
            proxy_v, proxy_i = _build_box_shadow_proxy(mesh)
            shadow_vbo = self.ctx.buffer(proxy_v.tobytes())
            shadow_ibo = self.ctx.buffer(proxy_i.tobytes())
            shadow_vao = self.ctx.vertex_array(
                self.shadow_inst_prog,
                [
                    (shadow_vbo, "3f", "in_pos"),
                    (inst_vbo, "4f/i", "in_inst"),
                ],
                index_buffer=shadow_ibo,
            )
        else:
            shadow_vbo = None
            shadow_ibo = None
            shadow_vao = self.ctx.vertex_array(
                self.shadow_inst_prog,
                [
                    (vbo, "3f 32x", "in_pos"),
                    (inst_vbo, "4f/i", "in_inst"),
                ],
                index_buffer=ibo,
            )

        m = model_matrix if model_matrix is not None else mat4_identity()
        return GPUInstancedDrawItem(
            vao=vao,
            shadow_vao=shadow_vao,
            material=material,
            instance_count=int(len(inst_arr)),
            model_matrix=m,
            model_bytes=to_gl(m),
            normal_mat_bytes=_normal_mat_bytes(m),
            vbo=vbo,
            ibo=ibo,
            inst_vbo=inst_vbo,
            shadow_vbo=shadow_vbo,
            shadow_ibo=shadow_ibo,
        )

    def invalidate_shadow_cache(self) -> None:
        """Force the cached 2048x2048 overhead shadow map to re-render on the next shadow pass."""
        self._shadow_cache_epoch += 1
        self._last_overhead_shadow_key = None

    def clear_static_items(self) -> None:
        for item in self.static_items:
            item.release()
        self.static_items.clear()
        for item in self.instanced_static_items:
            item.release()
        self.instanced_static_items.clear()
        self.invalidate_shadow_cache()

    def release_queued_textures(self) -> None:
        for tex in list(self._textures_to_release):
            try:
                if getattr(tex, "glo", 0) and type(getattr(tex, "mglo", None)).__name__ != "InvalidObject":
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
        for obj in (
            self._fixture_vao,
            self._fixture_vbo,
            self.shadow_fbo,
            self.shadow_tex,
            *self.led_shadow_fbo,
            *self.led_shadow_tex,
            self.pbr_prog,
            self.pbr_inst_prog,
            self.shadow_prog,
            self.shadow_inst_prog,
            self.diffuser_prog,
        ):
            try:
                obj.release()
            except Exception:
                pass
        self.led_shadow_fbo.clear()
        self.led_shadow_tex.clear()
        try:
            self.maze_grid_tex.release()
        except Exception:
            pass
        if self._post is not None:
            self._post.release()
            self._post = None

    def post_process_hdr(
        self,
        hdr_tex: moderngl.Texture,
        dst_fbo: moderngl.Framebuffer,
        vp_w: int,
        vp_h: int,
        bloom_intensity: float,
    ) -> None:
        """Apply quarter-res separable HDR bloom + ACES tone mapping into dst_fbo."""
        if self._post is None:
            self._post = PostProcessor(self.ctx)
        self._post.process(hdr_tex, dst_fbo, vp_w, vp_h, bloom_intensity)

    def set_maze_grid(self, maze: Any) -> None:
        """Upload a compact (cols, rows, 4) uint8 maze-grid texture for GLSL DDA raytracing."""
        cols = int(getattr(maze, "cols", 0))
        rows = int(getattr(maze, "rows", 0))
        if cols <= 0 or rows <= 0:
            return
        grid = np.zeros((rows, cols, 4), dtype=np.uint8)
        for tile in maze.tiles.values():
            c, r = int(tile.col), int(tile.row)
            if 0 <= c < cols and 0 <= r < rows:
                walls = tile.walls
                wmask = (
                    (1 if walls.get("north") else 0)
                    | (2 if walls.get("east") else 0)
                    | (4 if walls.get("south") else 0)
                    | (8 if walls.get("west") else 0)
                )
                grid[r, c, 0] = wmask
                grid[r, c, 1] = _FLOOR_TYPE_ID.get(tile.floor, 0)
                grid[r, c, 3] = 255
        # Encode victim color-bleed hint into B channel
        for v in getattr(maze, "victims", ()):
            c, r = int(v.col), int(v.row)
            if 0 <= c < cols and 0 <= r < rows:
                if getattr(v, "type", "") == "smiley":
                    grid[r, c, 2] = 1
                else:
                    rings = getattr(v, "rings", ())
                    ring0 = str(rings[0]).lower() if rings else ""
                    if "d32f2f" in ring0 or "red" in ring0:
                        grid[r, c, 2] = 2
                    elif "fbc02d" in ring0 or "yellow" in ring0:
                        grid[r, c, 2] = 3
                    elif "388e3c" in ring0 or "green" in ring0:
                        grid[r, c, 2] = 4
                    else:
                        grid[r, c, 2] = 1
        try:
            self.maze_grid_tex.release()
        except Exception:
            pass
        self.maze_grid_tex = self.ctx.texture((cols, rows), 4, grid.tobytes())
        self.maze_grid_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._maze_dims = (cols, rows)
        self._maze_tile_size = float(maze.settings.tile_size_m)
        self._maze_wall_h = float(maze.settings.wall_height_m)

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

    def _primary_light_key(self, lighting: LightingSettings | None) -> tuple:
        active = self._active_diffusers(lighting) if lighting is not None else []
        prim = active[0] if active else OverheadLight()
        return (
            round(float(prim.height), 4),
            round(float(prim.offset_x), 4),
            round(float(prim.offset_z), 4),
            round(float(self.maze_extent_m), 4),
        )

    def _lighting_key(self, lighting: LightingSettings) -> tuple:
        active = self._active_diffusers(lighting)
        lights_sig = tuple(
            (
                float(l.height),
                float(l.offset_x),
                float(l.offset_z),
                float(l.size),
                float(l.kelvin),
                float(l.intensity),
            )
            for l in active
        )
        return (
            lights_sig,
            float(lighting.shadow_softness),
            float(lighting.bounce_intensity),
            float(lighting.exposure),
            float(lighting.surface_noise),
            float(lighting.noise_seed),
            float(lighting.led_left_brightness),
            float(lighting.led_right_brightness),
            float(lighting.led_falloff),
            float(lighting.led_cone_deg),
            bool(lighting.raytraced_fx),
            lighting.arena_quality,
            lighting.fisheye_quality,
            bool(lighting.rt_reflections),
            bool(lighting.rt_soft_shadows_gi),
            bool(lighting.hdr_bloom),
            float(lighting.bloom_intensity),
            bool(lighting.material_detail),
        )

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

    def begin_frame(
        self,
        lighting: LightingSettings,
        led_pos: tuple[np.ndarray, np.ndarray] | None = None,
        led_dir: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Upload lighting/LED uniforms once per frame (or when dirty) across all PBR shaders."""
        self._sync_lighting_uniforms(lighting, led_pos, led_dir)

    def _sync_lighting_uniforms(
        self,
        lighting: LightingSettings,
        led_pos: tuple[np.ndarray, np.ndarray] | None,
        led_dir: tuple[np.ndarray, np.ndarray] | None,
    ) -> None:
        l_key = self._lighting_key(lighting)
        if l_key != self._last_lighting_key:
            self._last_lighting_key = l_key
            active = self._active_diffusers(lighting)
            self._cached_active_diffusers = active
            n_diff = len(active)
            self._d_pos.fill(0.0)
            self._d_size.fill(1.0)
            self._d_col.fill(0.0)
            self._d_int.fill(0.0)
            for idx, light in enumerate(active):
                self._d_pos[idx] = self._diffuser_pos(light)
                self._d_size[idx] = float(light.size)
                self._d_col[idx] = kelvin_to_rgb(light.kelvin)
                self._d_int[idx] = float(light.intensity)

            d_pos_b = self._d_pos.tobytes()
            d_size_b = self._d_size.tobytes()
            d_col_b = self._d_col.tobytes()
            d_int_b = self._d_int.tobytes()
            self._led_bright_arr[0] = float(lighting.led_left_brightness)
            self._led_bright_arr[1] = float(lighting.led_right_brightness)
            led_bright_b = self._led_bright_arr.tobytes()
            cone_cos = float(math.cos(math.radians(lighting.led_cone_deg * 0.5)))

            for p in (self.pbr_prog, self.pbr_inst_prog):
                p["u_num_diffusers"].value = n_diff
                p["u_diff_pos"].write(d_pos_b)
                p["u_diff_size"].write(d_size_b)
                p["u_diff_color"].write(d_col_b)
                p["u_diff_intensity"].write(d_int_b)
                p["u_shadow_softness"].value = float(lighting.shadow_softness)
                p["u_bounce_intensity"].value = float(lighting.bounce_intensity)
                p["u_exposure"].value = float(lighting.exposure)
                p["u_surface_noise"].value = float(lighting.surface_noise)
                p["u_noise_seed"].value = float(lighting.noise_seed)
                p["u_led_brightness"].write(led_bright_b)
                p["u_led_falloff"].value = float(lighting.led_falloff)
                p["u_led_cone_cos"].value = cone_cos
                if "u_raytraced_fx" in p:
                    p["u_raytraced_fx"].value = 1 if lighting.raytraced_fx else 0

        if led_pos is not None and led_dir is not None:
            self._led_pos_arr[0] = led_pos[0]
            self._led_pos_arr[1] = led_pos[1]
            self._led_dir_arr[0] = led_dir[0]
            self._led_dir_arr[1] = led_dir[1]
            pos_b = self._led_pos_arr.tobytes()
            dir_b = self._led_dir_arr.tobytes()
            pose_b = pos_b + dir_b
            if pose_b != self._last_led_pose_bytes:
                self._last_led_pose_bytes = pose_b
                for p in (self.pbr_prog, self.pbr_inst_prog):
                    p["u_led_pos"].write(pos_b)
                    p["u_led_dir"].write(dir_b)

        if self.light_vp_bytes != self._last_light_vp_uploaded:
            self._last_light_vp_uploaded = self.light_vp_bytes
            for p in (self.pbr_prog, self.pbr_inst_prog):
                p["u_light_vp"].write(self.light_vp_bytes)

        if self.led_vp_bytes != self._last_led_vp_uploaded:
            self._last_led_vp_uploaded = self.led_vp_bytes
            for p in (self.pbr_prog, self.pbr_inst_prog):
                p["u_led_vp"].write(self.led_vp_bytes)

    def _render_shadow_geometry(self, vp_bytes: bytes, robot_bytes: bytes | None) -> None:
        if self.static_items or (robot_bytes is not None and self.robot_items):
            self.shadow_prog["u_light_vp"].write(vp_bytes)
            for item in self.static_items:
                self.shadow_prog["u_model"].write(item.model_bytes)
                item.shadow_vao.render()
            if robot_bytes is not None:
                for item in self.robot_items:
                    self.shadow_prog["u_model"].write(robot_bytes)
                    item.shadow_vao.render()
        if self.instanced_static_items:
            self.shadow_inst_prog["u_light_vp"].write(vp_bytes)
            for inst_item in self.instanced_static_items:
                self.shadow_inst_prog["u_model"].write(inst_item.model_bytes)
                inst_item.shadow_vao.render(instances=inst_item.instance_count)

    def render_shadow_map(
        self,
        robot_model: np.ndarray,
        led_pos: tuple[np.ndarray, np.ndarray] | None = None,
        led_dir: tuple[np.ndarray, np.ndarray] | None = None,
        lighting: LightingSettings | None = None,
        force_overhead: bool = False,
    ) -> None:
        self.ctx.enable(moderngl.DEPTH_TEST)

        # 1. Primary overhead diffuser shadow pass (cached unless static geometry or overhead light changed)
        static_sig = (
            tuple(id(it) for it in self.static_items),
            tuple(id(it) for it in self.instanced_static_items),
            self._shadow_cache_epoch,
        )
        robot_bytes = to_gl(robot_model) if self.robot_items else None
        overhead_key = (static_sig, self._primary_light_key(lighting), robot_bytes or b"")
        if force_overhead or overhead_key != self._last_overhead_shadow_key:
            if lighting is not None:
                self._update_diffuser_vp(lighting)
            self._last_overhead_shadow_key = overhead_key
            self.shadow_fbo.use()
            self.ctx.viewport = (0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
            self.ctx.clear(depth=1.0)
            self._render_shadow_geometry(self.light_vp_bytes, robot_bytes)

        # 2. Robot side-mounted LED shadow passes (384x384) — skip disabled LEDs
        if led_pos is not None and led_dir is not None:
            led_bright = (
                (float(lighting.led_left_brightness), float(lighting.led_right_brightness))
                if lighting is not None
                else (1.0, 1.0)
            )
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            vp_list: list[bytes] = [to_gl(self.led_vp[0]), to_gl(self.led_vp[1])]
            any_updated = False
            for i in range(2):
                if led_bright[i] <= 0.001:
                    continue
                any_updated = True
                view = mat4_look_at(led_pos[i], led_pos[i] + led_dir[i], up)
                self.led_vp[i] = self.led_proj @ view
                vp_b = to_gl(self.led_vp[i])
                vp_list[i] = vp_b
                self.led_shadow_fbo[i].use()
                self.ctx.viewport = (0, 0, LED_SHADOW_MAP_SIZE, LED_SHADOW_MAP_SIZE)
                self.ctx.clear(depth=1.0)
                self._render_shadow_geometry(vp_b, None)
            if any_updated:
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
        shadow_taps: int | None = None,
        render_target: Literal["arena", "fisheye"] = "arena",
        hdr_output: bool = False,
    ) -> None:
        fbo.use()
        self.ctx.viewport = viewport
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)
        if hdr_output:
            self.ctx.clear(0.005, 0.006, 0.008, 1.0, depth=1.0)
        else:
            self.ctx.clear(0.06, 0.07, 0.08, 1.0, depth=1.0)

        self._sync_lighting_uniforms(lighting, led_pos, led_dir)
        flags = resolve_render_flags(lighting, render_target)

        vp_bytes = to_gl(vp_matrix)
        cam_tuple = (float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        taps_i = int(shadow_taps if shadow_taps is not None else flags.shadow_taps)

        self.shadow_tex.use(location=3)
        self.led_shadow_tex[0].use(location=4)
        self.led_shadow_tex[1].use(location=5)
        self.maze_grid_tex.use(location=6)

        for prog in (self.pbr_prog, self.pbr_inst_prog):
            prog["u_vp"].write(vp_bytes)
            prog["u_cam_pos"].value = cam_tuple
            prog["u_shadow_taps"].value = taps_i
            if "u_maze_dims" in prog:
                prog["u_maze_dims"].value = self._maze_dims
                prog["u_maze_tile_size"].value = self._maze_tile_size
                prog["u_maze_wall_h"].value = self._maze_wall_h
                prog["u_rt_reflections"].value = 1 if flags.rt_reflections else 0
                prog["u_rt_soft_shadows_gi"].value = 1 if flags.rt_soft_shadows_gi else 0
                prog["u_material_detail"].value = 1 if flags.material_detail else 0
                prog["u_hdr_mode"].value = 1 if hdr_output else 0

        p = self.pbr_prog

        for item in self.static_items:
            p["u_model"].write(item.model_bytes)
            p["u_normal_mat"].write(item.normal_mat_bytes)
            p["u_metallic"].value = float(item.material.metallic)
            item.material.albedo.use(location=0)
            item.material.roughness.use(location=1)
            item.material.normal.use(location=2)
            item.vao.render()

        if include_robot and self.robot_items:
            robot_bytes = to_gl(robot_model)
            robot_nmat_bytes = _normal_mat_bytes(robot_model)
            p["u_model"].write(robot_bytes)
            p["u_normal_mat"].write(robot_nmat_bytes)
            for item in self.robot_items:
                p["u_metallic"].value = float(item.material.metallic)
                item.material.albedo.use(location=0)
                item.material.roughness.use(location=1)
                item.material.normal.use(location=2)
                item.vao.render()

        if self.instanced_static_items:
            pi = self.pbr_inst_prog
            for inst_item in self.instanced_static_items:
                pi["u_model"].write(inst_item.model_bytes)
                pi["u_normal_mat"].write(inst_item.normal_mat_bytes)
                pi["u_metallic"].value = float(inst_item.material.metallic)
                inst_item.material.albedo.use(location=0)
                inst_item.material.roughness.use(location=1)
                inst_item.material.normal.use(location=2)
                inst_item.vao.render(instances=inst_item.instance_count)

        # Render visible overhead softbox diffuser fixtures (only for 3rd-person view, never robot cams)
        active = self._cached_active_diffusers
        if include_robot and lighting.show_light_fixtures and active:
            self.diffuser_prog["u_vp"].write(vp_bytes)
            for idx, light in enumerate(active):
                pos = self._d_pos[idx]
                model = mat4_translate(float(pos[0]), float(pos[1]), float(pos[2])) @ mat4_scale(
                    float(light.size), 0.035, float(light.size)
                )
                self.diffuser_prog["u_model"].write(to_gl(model))
                self.diffuser_prog["u_emissive_color"].value = (
                    float(self._d_col[idx, 0]),
                    float(self._d_col[idx, 1]),
                    float(self._d_col[idx, 2]),
                )
                self.diffuser_prog["u_emissive_strength"].value = float(light.intensity) * 0.45
                if "u_hdr_mode" in self.diffuser_prog:
                    self.diffuser_prog["u_hdr_mode"].value = 1 if hdr_output else 0
                self._fixture_vao.render()


class PostProcessor:
    """Quarter-res separable HDR bloom + ACES tone-mapping post-processor."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        vert = load_shader("fullscreen.vert")
        self.extract_prog = ctx.program(vertex_shader=vert, fragment_shader=load_shader("bloom_extract.frag"))
        self.blur_prog = ctx.program(vertex_shader=vert, fragment_shader=load_shader("bloom_blur.frag"))
        self.comp_prog = ctx.program(vertex_shader=vert, fragment_shader=load_shader("bloom_composite.frag"))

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
        self.vbo = ctx.buffer(quad.tobytes())
        self.vaos = {
            "extract": ctx.vertex_array(self.extract_prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")]),
            "blur": ctx.vertex_array(self.blur_prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")]),
            "comp": ctx.vertex_array(self.comp_prog, [(self.vbo, "2f 2f", "in_pos", "in_uv")]),
        }
        self._size: tuple[int, int] = (0, 0)
        self._tex: list[moderngl.Texture] = []
        self._fbos: list[moderngl.Framebuffer] = []

    def _ensure_targets(self, bw: int, bh: int) -> None:
        if self._size == (bw, bh) and len(self._fbos) == 2:
            return
        self._release_targets()
        for _ in range(2):
            tex = self.ctx.texture((bw, bh), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = self.ctx.framebuffer(color_attachments=[tex])
            self._tex.append(tex)
            self._fbos.append(fbo)
        self._size = (bw, bh)

    def _release_targets(self) -> None:
        for obj in (*self._fbos, *self._tex):
            try:
                obj.release()
            except Exception:
                pass
        self._fbos.clear()
        self._tex.clear()
        self._size = (0, 0)

    def process(
        self,
        hdr_tex: moderngl.Texture,
        dst_fbo: moderngl.Framebuffer,
        vp_w: int,
        vp_h: int,
        bloom_intensity: float,
    ) -> None:
        bw = max(vp_w // 4, 16)
        bh = max(vp_h // 4, 16)
        self._ensure_targets(bw, bh)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        # 1. Extract bright HDR peaks (> 1.05) into ping[0]
        self._fbos[0].use()
        self.ctx.viewport = (0, 0, bw, bh)
        hdr_tex.use(location=0)
        self.extract_prog["u_scene"].value = 0
        self.extract_prog["u_threshold"].value = 1.05
        self.extract_prog["u_soft_knee"].value = 0.5
        self.vaos["extract"].render()

        # 2. Separable 2-pass Gaussian blur (H then V)
        self.blur_prog["u_tex"].value = 0
        for _ in range(2):
            self._fbos[1].use()
            self._tex[0].use(location=0)
            self.blur_prog["u_texel_dir"].value = (1.0 / bw, 0.0)
            self.vaos["blur"].render()

            self._fbos[0].use()
            self._tex[1].use(location=0)
            self.blur_prog["u_texel_dir"].value = (0.0, 1.0 / bh)
            self.vaos["blur"].render()

        # 3. Composite HDR scene + bloom -> ACES tone map into dst_fbo
        dst_fbo.use()
        self.ctx.viewport = (0, 0, vp_w, vp_h)
        hdr_tex.use(location=0)
        self._tex[0].use(location=1)
        self.comp_prog["u_scene"].value = 0
        self.comp_prog["u_bloom"].value = 1
        self.comp_prog["u_bloom_intensity"].value = float(bloom_intensity)
        self.vaos["comp"].render()

    def release(self) -> None:
        self._release_targets()
        for obj in (*self.vaos.values(), self.vbo, self.extract_prog, self.blur_prog, self.comp_prog):
            try:
                obj.release()
            except Exception:
                pass
        self.vaos.clear()


class DebugLinesRenderer:
    """Lightweight 3D line & arrow renderer for ToF rays and desired-heading vectors."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(
            vertex_shader=load_shader("line.vert"),
            fragment_shader=load_shader("line.frag"),
        )
        self.vbo = ctx.buffer(reserve=4096)
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "3f 3f", "in_pos", "in_color")])

    def render(
        self,
        vp_matrix: np.ndarray,
        segments: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float]]],
    ) -> None:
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

    def release(self) -> None:
        for obj in (self.vao, self.vbo, self.prog):
            try:
                obj.release()
            except Exception:
                pass
