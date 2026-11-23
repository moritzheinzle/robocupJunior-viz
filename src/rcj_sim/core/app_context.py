"""Headless-friendly application context, scene manager, and GPU resource owner.

Replaces the ad-hoc ``globals()`` bag in ``main.py`` with explicit typed state
and deterministic cleanup of all ModernGL FBOs, textures, materials, and workers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import moderngl
import numpy as np

from ..dataset.studio_scene import release_studio_cache
from ..render.fisheye_rig import DualFisheyeRig, FisheyeParams
from ..render.mesh_builder import (
    _collect_alu_post_instances,
    build_floor_meshes,
    build_robot_meshes,
    build_victim_mesh,
    build_walls_mesh,
)
from ..render.pbr_renderer import DebugLinesRenderer, LightingSettings, PBRRenderer
from ..render.textures import (
    PBRMaterialCache,
    generate_alu_extrusion_pbr,
    generate_floor_tile_pbr,
    generate_plaster_wall_pbr,
    generate_victim_pbr,
    generate_white_wall_pbr,
    load_alu_4k_pbr,
    load_alu_metal009_4k_pbr,
    load_plywood_4k_pbr,
)
from ..vision.worker import VisionWorker
from .maze_schema import MazeData, load_maze
from .robot_controller import RobotController


@dataclass
class PreparedScene:
    """CPU-side result of :meth:`AppContext.prepare_scene` (no GL objects)."""

    maze: MazeData
    floor_meshes: dict[str, Any] = field(default_factory=dict)
    wall_mesh: Any = None
    wall_aabbs: list[Any] = field(default_factory=list)
    post_template: Any = None
    post_instances: Any = None
    victims: list[tuple[str, Any, Any]] = field(default_factory=list)  # (victim id, mesh, PBRTextureSet)


class OrbitCamera:
    """Smooth 3rd-person orbit camera around the maze / robot."""

    def __init__(self, target: np.ndarray, distance: float = 1.65) -> None:
        self.target = target.astype(np.float32)
        self.distance = float(distance)
        self.yaw = -0.65
        self.pitch = 0.72
        self._dragging = False
        self._last_x = 0.0
        self._last_y = 0.0

    def center_on_maze(self, maze: MazeData, reset_distance: bool = False) -> None:
        self.target = np.array(
            [
                maze.cols * maze.settings.tile_size_m * 0.5,
                0.05,
                maze.rows * maze.settings.tile_size_m * 0.5,
            ],
            dtype=np.float32,
        )
        if reset_distance:
            self.distance = max(1.4, max(maze.cols, maze.rows) * maze.settings.tile_size_m * 0.95)

    def handle_mouse(self, window: Any, want_mouse: bool, glfw_mod: Any) -> None:
        if want_mouse:
            self._dragging = False
            return
        left_down = glfw_mod.get_mouse_button(window, glfw_mod.MOUSE_BUTTON_LEFT) == glfw_mod.PRESS
        right_down = glfw_mod.get_mouse_button(window, glfw_mod.MOUSE_BUTTON_RIGHT) == glfw_mod.PRESS
        cx, cy = glfw_mod.get_cursor_pos(window)
        if left_down or right_down:
            if self._dragging:
                dx = cx - self._last_x
                dy = cy - self._last_y
                if left_down:
                    self.yaw -= dx * 0.006
                    self.pitch = max(0.15, min(1.48, self.pitch + dy * 0.006))
                elif right_down:
                    pan_scale = self.distance * 0.0014
                    right_x = math.cos(self.yaw)
                    right_z = -math.sin(self.yaw)
                    fwd_x = -math.sin(self.yaw)
                    fwd_z = -math.cos(self.yaw)
                    self.target[0] -= (dx * right_x - dy * fwd_x) * pan_scale
                    self.target[2] -= (dx * right_z - dy * fwd_z) * pan_scale
            self._dragging = True
            self._last_x, self._last_y = cx, cy
        else:
            self._dragging = False

    def zoom(self, yoffset: float) -> None:
        self.distance = max(0.45, min(5.0, self.distance * (0.90 ** yoffset)))

    def position(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        sp = math.sin(self.pitch)
        return self.target + np.array(
            [
                self.distance * cp * math.sin(self.yaw),
                self.distance * sp,
                self.distance * cp * math.cos(self.yaw),
            ],
            dtype=np.float32,
        )


@dataclass
class RenderResources:
    """Owns all dynamic FBOs, preview textures, and frame-cache signatures."""

    sim_fbo: moderngl.Framebuffer | None = None
    sim_tex: moderngl.Texture | None = None
    sim_depth: moderngl.Renderbuffer | None = None

    # MSAA main view (web server): multisampled render target + single-sample resolve target.
    msaa_fbo: moderngl.Framebuffer | None = None
    msaa_color: moderngl.Renderbuffer | None = None
    msaa_depth: moderngl.Renderbuffer | None = None
    msaa_resolve_fbo: moderngl.Framebuffer | None = None
    msaa_resolve_tex: moderngl.Texture | None = None
    msaa_samples: int = 0

    vision_tex_l: moderngl.Texture | None = None
    vision_tex_r: moderngl.Texture | None = None
    vision_roi_texs: list[moderngl.Texture] = field(default_factory=list)

    sim_det_l_tex: moderngl.Texture | None = None
    sim_det_r_tex: moderngl.Texture | None = None

    eval_snap_tex: moderngl.Texture | None = None
    eval_ann_tex: moderngl.Texture | None = None
    evolve_preview_tex: moderngl.Texture | None = None
    last_evolve_preview_key: Any = None

    pi_stream_tex: moderngl.Texture | None = None
    cm5_vis_tex: moderngl.Texture | None = None

    msaa_hdr_color: moderngl.Renderbuffer | None = None
    msaa_hdr_depth: moderngl.Renderbuffer | None = None
    msaa_hdr_fbo: moderngl.Framebuffer | None = None
    msaa_hdr_tex: moderngl.Texture | None = None
    msaa_hdr_resolve_fbo: moderngl.Framebuffer | None = None
    msaa_hdr_samples: int = 0

    # Cache keys & runtime counters (previously stored in globals())
    last_sim_sig: Any = None
    last_vp_sig: Any = None
    last_det_sig: Any = None
    last_det_t: float = 0.0
    last_det_ver: int = -1
    last_eval_snap_sig: Any = None
    vision_inspect_key: Any = None
    vision_dual_sig: Any = None
    last_ext_dual_seq: tuple[int, int] = (-1, -1)

    replay_acc: float = 0.0
    victim_frame_gen: int = 0
    last_victim_grain: float = 0.0
    last_victim_jpeg: int = 100
    last_victim_mb: int = 0
    last_victim_vig: float = 0.0
    last_victim_ca: float = 0.0

    export_gen: Any = None

    def ensure_sim_fbo(self, ctx: moderngl.Context, vp_w: int, vp_h: int) -> tuple[moderngl.Framebuffer, moderngl.Texture]:
        if self.sim_tex is None or self.sim_tex.size != (vp_w, vp_h):
            for obj in (self.sim_fbo, self.sim_tex, self.sim_depth):
                if obj is not None:
                    obj.release()
            self.sim_tex = ctx.texture((vp_w, vp_h), 4)
            self.sim_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.sim_depth = ctx.depth_renderbuffer((vp_w, vp_h))
            self.sim_fbo = ctx.framebuffer(
                color_attachments=[self.sim_tex],
                depth_attachment=self.sim_depth,
            )
        return self.sim_fbo, self.sim_tex  # type: ignore[return-value]

    def ensure_msaa_sim_fbo(
        self, ctx: moderngl.Context, vp_w: int, vp_h: int, samples: int = 4
    ) -> tuple[moderngl.Framebuffer, moderngl.Framebuffer, moderngl.Texture]:
        """Return ``(msaa_fbo, resolve_fbo, resolve_tex)`` for a ``vp_w x vp_h`` main view.

        Render into ``msaa_fbo``, then ``ctx.copy_framebuffer(resolve_fbo, msaa_fbo)`` and read ``resolve_tex``.
        Reallocated only when the size or sample count changes.
        """
        if self.msaa_resolve_tex is None or self.msaa_resolve_tex.size != (vp_w, vp_h) or self.msaa_samples != samples:
            self._release_msaa()
            self.msaa_resolve_tex = ctx.texture((vp_w, vp_h), 4)
            self.msaa_resolve_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.msaa_resolve_fbo = ctx.framebuffer(color_attachments=[self.msaa_resolve_tex])
            self.msaa_color = ctx.renderbuffer((vp_w, vp_h), 4, samples=samples)
            self.msaa_depth = ctx.depth_renderbuffer((vp_w, vp_h), samples=samples)
            self.msaa_fbo = ctx.framebuffer(color_attachments=[self.msaa_color], depth_attachment=self.msaa_depth)
            self.msaa_samples = samples
        return self.msaa_fbo, self.msaa_resolve_fbo, self.msaa_resolve_tex  # type: ignore[return-value]

    def ensure_hdr_msaa_sim_fbo(
        self, ctx: moderngl.Context, vp_w: int, vp_h: int, samples: int = 4
    ) -> tuple[moderngl.Framebuffer, moderngl.Framebuffer, moderngl.Texture]:
        """Return ``(hdr_msaa_fbo, hdr_resolve_fbo, hdr_resolve_tex)`` with RGBA16F color for HDR bloom."""
        if (
            self.msaa_hdr_tex is None
            or self.msaa_hdr_tex.size != (vp_w, vp_h)
            or self.msaa_hdr_samples != samples
        ):
            self._release_hdr_msaa()
            self.msaa_hdr_tex = ctx.texture((vp_w, vp_h), 4, dtype="f2")
            self.msaa_hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.msaa_hdr_tex.repeat_x = False
            self.msaa_hdr_tex.repeat_y = False
            self.msaa_hdr_resolve_fbo = ctx.framebuffer(color_attachments=[self.msaa_hdr_tex])
            self.msaa_hdr_color = ctx.renderbuffer((vp_w, vp_h), 4, samples=samples, dtype="f2")
            self.msaa_hdr_depth = ctx.depth_renderbuffer((vp_w, vp_h), samples=samples)
            self.msaa_hdr_fbo = ctx.framebuffer(
                color_attachments=[self.msaa_hdr_color], depth_attachment=self.msaa_hdr_depth
            )
            self.msaa_hdr_samples = samples
        return self.msaa_hdr_fbo, self.msaa_hdr_resolve_fbo, self.msaa_hdr_tex  # type: ignore[return-value]

    def _release_hdr_msaa(self) -> None:
        for obj in (
            self.msaa_hdr_fbo,
            self.msaa_hdr_resolve_fbo,
            self.msaa_hdr_color,
            self.msaa_hdr_depth,
            self.msaa_hdr_tex,
        ):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self.msaa_hdr_fbo = self.msaa_hdr_resolve_fbo = self.msaa_hdr_color = self.msaa_hdr_depth = self.msaa_hdr_tex = None
        self.msaa_hdr_samples = 0

    def _release_msaa(self) -> None:
        self._release_hdr_msaa()
        for obj in (self.msaa_fbo, self.msaa_resolve_fbo, self.msaa_color, self.msaa_depth, self.msaa_resolve_tex):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self.msaa_fbo = self.msaa_resolve_fbo = self.msaa_color = self.msaa_depth = self.msaa_resolve_tex = None
        self.msaa_samples = 0

    def release(self) -> None:
        self._release_msaa()
        if self.export_gen is not None:
            try:
                self.export_gen.close()
            except Exception:
                pass
            self.export_gen = None
        for obj in (
            self.sim_fbo,
            self.sim_tex,
            self.sim_depth,
            self.vision_tex_l,
            self.vision_tex_r,
            self.sim_det_l_tex,
            self.sim_det_r_tex,
            self.eval_snap_tex,
            self.eval_ann_tex,
            self.evolve_preview_tex,
            self.pi_stream_tex,
            self.cm5_vis_tex,
        ):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        for tex in self.vision_roi_texs:
            try:
                tex.release()
            except Exception:
                pass
        self.vision_roi_texs.clear()


class AppContext:
    """Central service container owning simulation, rendering, materials, and workers."""

    def __init__(
        self,
        ctx: moderngl.Context,
        root_dir: Path,
        maze: MazeData,
        calib_path: Path | None = None,
    ) -> None:
        self.ctx = ctx
        self.root_dir = root_dir
        self.assets_dir = root_dir / "assets"
        self.maze = maze

        maze_extent = max(maze.cols, maze.rows) * maze.settings.tile_size_m
        self.renderer = PBRRenderer(ctx, maze_extent_m=maze_extent)
        self.debug_lines = DebugLinesRenderer(ctx)
        self.overlay_renderer = None  # created lazily by render.debug_overlay
        self.rig = DualFisheyeRig(ctx, cube_size=320, out_width=640, out_height=480)
        self.lighting = LightingSettings()
        self.fisheye = FisheyeParams()
        if calib_path is not None:
            self.fisheye.load_calibration_json(calib_path)

        self.orbit = OrbitCamera(
            target=np.array([maze_extent * 0.5, 0.05, maze_extent * 0.5], dtype=np.float32),
            distance=max(1.4, maze_extent * 0.95),
        )
        self.resources = RenderResources()
        self.vision_worker = VisionWorker(name="LiveVisionWorker")

        # Lazy PBR material registry (only loads active presets at startup; disk-cached)
        self.materials = PBRMaterialCache()
        self._register_material_presets()

        # Upload CAD robot meshes (loaded from assets/models/robot.step, @lru_cache'd)
        for mesh_data, rgb, rough in build_robot_meshes():
            mat = self.renderer.upload_solid_material(
                rgb,
                roughness_val=rough,
                metallic=0.35 if rough < 0.5 else 0.05,
            )
            item = self.renderer.create_draw_item(mesh_data, mat)
            if item:
                self.renderer.robot_items.append(item)

        self.white_floor_item: Any = None
        self.wall_item: Any = None
        self.posts_item: Any = None
        self.victim_items: dict[str, Any] = {}
        self.robot: RobotController = RobotController(maze=maze, wall_aabbs=[])

    def _register_material_presets(self) -> None:
        plywood_dir = self.assets_dir / "textures" / "plywood"
        alu_dir = self.assets_dir / "textures" / "aluminium"
        alu2_dir = self.assets_dir / "textures" / "aluminium2"

        # Floor presets (white variants)
        self.materials.register(("floor", 0), lambda: generate_floor_tile_pbr("white"), metallic=0.0)
        self.materials.register(("floor", 1), lambda: generate_floor_tile_pbr("white_gloss"), metallic=0.04)
        self.materials.register(("floor", 2), lambda: generate_floor_tile_pbr("white_scuffed"), metallic=0.0)

        # Wall presets (lazy-loaded + disk-cached 4K maps)
        self.materials.register(("wall", 0), lambda: load_plywood_4k_pbr(plywood_dir, white_painted=True), metallic=0.0)
        self.materials.register(("wall", 1), lambda: load_plywood_4k_pbr(plywood_dir, white_painted=False), metallic=0.0)
        self.materials.register(("wall", 2), lambda: generate_white_wall_pbr(size=512), metallic=0.0)
        self.materials.register(("wall", 3), lambda: generate_plaster_wall_pbr(size=512), metallic=0.0)

        # Aluminum post presets (lazy-loaded + disk-cached 4K maps)
        self.materials.register(("alu", 0), lambda: load_alu_4k_pbr(alu_dir), metallic=0.88)
        self.materials.register(("alu", 1), lambda: load_alu_metal009_4k_pbr(alu2_dir), metallic=0.92)
        self.materials.register(("alu", 2), lambda: generate_alu_extrusion_pbr(dark=False), metallic=0.88)
        self.materials.register(("alu", 3), lambda: generate_alu_extrusion_pbr(dark=True), metallic=0.82)

    def get_floor_mat(self, preset_idx: int) -> Any:
        return self.materials.get(("floor", int(preset_idx)), self.renderer)

    def get_wall_mat(self, preset_idx: int) -> Any:
        return self.materials.get(("wall", int(preset_idx)), self.renderer)

    def get_alu_mat(self, preset_idx: int) -> Any:
        return self.materials.get(("alu", int(preset_idx)), self.renderer)

    def _register_special_floor(self, ftype: str) -> tuple[str, str]:
        key = ("floor_special", ftype)
        if not self.materials.is_loaded(key) and not self.materials.is_registered(key):
            metallic = 0.65 if ftype == "silver" else 0.0
            self.materials.register(key, lambda ft=ftype: generate_floor_tile_pbr(ft), metallic=metallic)
        return key

    def prefetch_special_floor(self, ftype: str) -> None:
        """Generate the CPU texture set of a coloured floor tile (thread-safe, no GL)."""
        self.materials.prefetch(self._register_special_floor(ftype))

    def get_special_floor_mat(self, ftype: str) -> Any:
        return self.materials.get(self._register_special_floor(ftype), self.renderer)

    def list_available_mazes(self) -> list[str]:
        if not self.assets_dir.exists():
            return []
        return sorted(
            str(p.relative_to(self.root_dir))
            for p in self.assets_dir.iterdir()
            if p.is_file() and (p.name.endswith(".json") or p.name.endswith(".rcjmaze"))
        )

    def prepare_scene(
        self,
        new_maze: MazeData,
        *,
        floor_preset_idx: int = 0,
        wall_preset_idx: int = 0,
        alu_preset_idx: int = 0,
    ) -> PreparedScene:
        """CPU half of a scene rebuild: meshes, post instances, victim meshes and textures (numpy only).

        Touches no GL object, so it may run on any thread (the web server runs it on the io pool). Material
        presets that are not on the GPU yet are generated/loaded from the disk cache here (``prefetch``), so the
        engine thread only has to upload them.
        """
        prep = PreparedScene(maze=new_maze)
        prep.floor_meshes = {k: m for k, m in build_floor_meshes(new_maze).items() if len(m.indices) > 0}
        prep.wall_mesh, prep.wall_aabbs = build_walls_mesh(new_maze)
        prep.post_template, prep.post_instances, post_aabbs = _collect_alu_post_instances(new_maze)
        prep.wall_aabbs = list(prep.wall_aabbs) + list(post_aabbs)
        prep.victims = [
            (v.id, build_victim_mesh(new_maze, v), generate_victim_pbr(v)) for v in new_maze.victims
        ]
        for ftype in prep.floor_meshes:
            if ftype != "white":
                self.prefetch_special_floor(ftype)
        for key in (("floor", int(floor_preset_idx)), ("wall", int(wall_preset_idx)), ("alu", int(alu_preset_idx))):
            self.materials.prefetch(key)
        return prep

    def upload_scene(
        self,
        prep: PreparedScene,
        *,
        floor_preset_idx: int = 0,
        wall_preset_idx: int = 0,
        alu_preset_idx: int = 0,
        reset_robot: bool = True,
    ) -> str:
        """GL half of a scene rebuild (engine/GL thread only): create buffers and textures, swap, free the old ones.

        The new GPU objects are built first and swapped in at the end, so a failure leaves the previous scene
        intact (the partial new objects are released); the old static items and victim textures are released
        after the swap (no leak across rebuilds).
        """
        new_maze = prep.maze
        r = self.renderer
        new_static: list[Any] = []
        new_instanced: list[Any] = []
        new_victims: dict[str, Any] = {}
        new_victim_mats: list[Any] = []
        try:
            new_white_item = None
            for ftype, mesh in prep.floor_meshes.items():
                mat = self.get_floor_mat(floor_preset_idx) if ftype == "white" else self.get_special_floor_mat(ftype)
                item = r.create_draw_item(mesh, mat)
                if item:
                    new_static.append(item)
                    if ftype == "white":
                        new_white_item = item
            new_wall_item = r.create_draw_item(prep.wall_mesh, self.get_wall_mat(wall_preset_idx))
            if new_wall_item:
                new_static.append(new_wall_item)
            new_posts_item = r.create_instanced_draw_item(
                prep.post_template,
                prep.post_instances,
                self.get_alu_mat(alu_preset_idx),
                use_box_shadow_proxy=True,
            )
            if new_posts_item is not None:
                new_instanced.append(new_posts_item)
            for vid, v_mesh, v_pbr in prep.victims:
                v_mat = r.upload_material(v_pbr, metallic=0.0, repeat=False)
                v_item = r.create_draw_item(v_mesh, v_mat)
                if v_item:
                    new_victim_mats.append(v_mat)
                    new_static.append(v_item)
                    new_victims[vid] = v_item
                else:
                    v_mat.release()
        except BaseException:
            for it in (*new_static, *new_instanced):
                it.release()
            for m in new_victim_mats:
                m.release()
            raise

        # swap, then free the previous scene
        old_victim_mats = [vi.material for vi in self.victim_items.values()]
        r.clear_static_items()
        for m in old_victim_mats:
            m.release()
        r.static_items.extend(new_static)
        r.instanced_static_items.extend(new_instanced)
        self.victim_items = new_victims
        extent = max(new_maze.cols, new_maze.rows) * new_maze.settings.tile_size_m
        r.maze_extent_m = extent
        r.maze_center = extent * 0.5

        self.maze = new_maze
        r.set_maze_grid(new_maze)
        r.invalidate_shadow_cache()
        self.resources.last_sim_sig = None
        self.resources.last_vp_sig = None
        self.white_floor_item = new_white_item
        self.wall_item = new_wall_item
        self.posts_item = new_posts_item

        if reset_robot:
            self.robot = RobotController(maze=new_maze, wall_aabbs=prep.wall_aabbs)
        else:
            self.robot.maze = new_maze
            self.robot.wall_aabbs = prep.wall_aabbs

        self.orbit.center_on_maze(new_maze, reset_distance=False)
        return (
            f"Loaded: {new_maze.name} ({new_maze.cols}x{new_maze.rows}, "
            f"{len(new_maze.victims)} victims)"
        )

    def rebuild_scene(
        self,
        new_maze: MazeData,
        *,
        floor_preset_idx: int = 0,
        wall_preset_idx: int = 0,
        alu_preset_idx: int = 0,
        reset_robot: bool = True,
    ) -> str:
        """Prepare + upload on the calling (GL) thread; the legacy desktop UI app uses this, the web server splits the two."""
        presets = dict(floor_preset_idx=floor_preset_idx, wall_preset_idx=wall_preset_idx, alu_preset_idx=alu_preset_idx)
        return self.upload_scene(self.prepare_scene(new_maze, **presets), reset_robot=reset_robot, **presets)

    def load_maze_file(
        self,
        target_path: Path,
        *,
        floor_preset_idx: int = 0,
        wall_preset_idx: int = 0,
        alu_preset_idx: int = 0,
    ) -> str:
        return self.rebuild_scene(
            load_maze(target_path),
            floor_preset_idx=floor_preset_idx,
            wall_preset_idx=wall_preset_idx,
            alu_preset_idx=alu_preset_idx,
            reset_robot=True,
        )

    def release(self) -> None:
        self.vision_worker.stop()
        self.resources.release()
        release_studio_cache(self.ctx)
        self.materials.release()
        self.debug_lines.release()
        if self.overlay_renderer is not None:
            self.overlay_renderer.release()
        self.renderer.release()
        self.rig.release()
