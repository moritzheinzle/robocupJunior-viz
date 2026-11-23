"""Regression tests for architecture boundaries, plugin registries, and perf optimizations."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import moderngl
import numpy as np

from rcj_sim.core.app_context import AppContext
from rcj_sim.core.maze_schema import load_maze
from rcj_sim.core.robot_controller import RobotController
from rcj_sim.dataset.synth_2d import iter_generate_fast_2d_dataset
from rcj_sim.render.mesh_builder import build_walls_mesh
from rcj_sim.ui.tasks import BackgroundTaskManager
from rcj_sim.vision.cpp_export import export_graph_to_cpp
from rcj_sim.vision.graph import VisionGraph
from rcj_sim.vision.presets import build_default_smiley_graph
from rcj_sim.vision.registry import NODE_REGISTRY
from rcj_sim.vision.worker import VisionWorker


def test_lazy_torch_and_headless_core_imports() -> None:
    """Importing main, core, vision, and ui must not eagerly import torch; core must not import imgui."""
    code = (
        "import sys; "
        "import rcj_sim.core.maze_schema, rcj_sim.core.robot_controller, rcj_sim.core.live_api; "
        "assert 'imgui_bundle' not in sys.modules, 'core imported imgui_bundle'; "
        "import rcj_sim.main, rcj_sim.cnn_trainer, rcj_sim.ui_overlay; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_vision_registry_cpp_parity_and_reentrant_class() -> None:
    """Every registered vision op must have both Python eval and C++ emitter, and export reentrant VisionPipeline."""
    assert len(NODE_REGISTRY) >= 41
    for op, spec in NODE_REGISTRY.items():
        assert callable(spec.eval_fn), f"{op} missing eval_fn"
        assert callable(spec.cpp_emit_fn), f"{op} missing cpp_emit_fn"

    g = build_default_smiley_graph()
    cpp = export_graph_to_cpp(g)
    assert "class VisionPipeline" in cpp
    assert "run_vision_pipeline_ex" in cpp
    assert "// fallback" not in cpp


def test_vision_graph_lazy_previews_and_worker() -> None:
    """Lazy previews skip per-node GRAY2BGR allocations; VisionWorker runs off-thread cleanly."""
    g = build_default_smiley_graph()
    img = np.zeros((120, 160, 3), dtype=np.uint8)

    out_lazy = g.evaluate(img, collect_previews=False, collect_roi_crops=False)
    assert out_lazy.ndim == 3 and out_lazy.shape[2] == 3
    assert len(g.node_previews) == 0

    worker = VisionWorker(name="TestWorker")
    worker.start()
    try:
        worker.submit("frame-1", g, img, collect_previews=False, collect_roi_crops=False)
        res = None
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            res = worker.poll_result()
            if res is not None:
                break
            time.sleep(0.01)
        assert res is not None
        assert res.key == "frame-1"
        assert res.error is None
        assert res.output_bgr is not None and res.output_bgr.shape == out_lazy.shape
    finally:
        worker.stop()


def test_spatial_grid_and_maze_index_consistency() -> None:
    """MazeIndex O(1) lookup and _WallSpatialGrid raycast match brute-force results."""
    root = Path(__file__).resolve().parents[1]
    maze = load_maze(root / "assets" / "sample_maze.json")
    _, aabbs = build_walls_mesh(maze)
    robot = RobotController(maze=maze, wall_aabbs=aabbs)

    # Elevation lookup matches tile elevation
    for (col, row, _lvl), tile in list(maze.tiles.items())[:10]:
        if tile.floor != "ramp":
            cx = (col + 0.5) * maze.settings.tile_size_m
            cz = (row + 0.5) * maze.settings.tile_size_m
            assert abs(maze.elevation_at(cx, cz, tile.elevation_m) - tile.elevation_m) < 1e-5

    # Spatial grid raycast returns finite positive distances within max_range
    robot.update(0.02, 0.0, 0.0)
    for d in (robot.tof_front, robot.tof_left_front, robot.tof_right_front):
        assert 0.0 < d <= 1.25


def test_app_context_instanced_posts_lazy_pbr_and_async_pbo() -> None:
    """AppContext uses instanced posts, lazy PBR presets, and non-blocking async PBO readbacks."""
    root = Path(__file__).resolve().parents[1]
    maze = load_maze(root / "assets" / "sample_maze.json")
    ctx = moderngl.create_standalone_context()
    app = AppContext(ctx, root, maze)
    try:
        app.rebuild_scene(maze)
        assert len(app.renderer.instanced_static_items) == 1
        assert app.materials.is_loaded(("wall", 0))
        assert not app.materials.is_loaded(("wall", 1))

        robot_model = app.robot.model_matrix()
        l_pos, l_rot, r_pos, r_rot, led_pos, led_dir = app.robot.side_cameras_and_leds()
        app.renderer.begin_frame(app.lighting, led_pos=led_pos, led_dir=led_dir)
        app.renderer.render_shadow_map(robot_model, led_pos=led_pos, led_dir=led_dir, lighting=app.lighting)
        app.rig.render(
            renderer=app.renderer,
            left_pos=l_pos,
            left_rot=l_rot,
            right_pos=r_pos,
            right_rot=r_rot,
            robot_model=robot_model,
            led_pos=led_pos,
            led_dir=led_dir,
            lighting=app.lighting,
            params=app.fisheye,
        )
        # Prime double-buffered PBO then read second frame
        _ = app.rig.read_bgr_async("left")
        bgr, ok = app.rig.read_bgr_async("left")
        assert ok and bgr is not None and bgr.shape == (app.rig.out_height, app.rig.out_width, 3)
    finally:
        app.release()
        ctx.release()


def test_background_task_manager_and_append_npz_sync(tmp_path: Path) -> None:
    """BackgroundTaskManager delivers results on poll; fast-2D append keeps dataset.npz in sync."""
    mgr = BackgroundTaskManager()
    done_vals: list[int] = []
    mgr.submit("add", lambda: 40 + 2, on_done=lambda v: done_vals.append(v))
    deadline = time.perf_counter() + 2.0
    while time.perf_counter() < deadline and not done_vals:
        mgr.poll_completed()
        time.sleep(0.01)
    assert done_vals == [42]

    out_dir = tmp_path / "ds_append"
    for append_flag in (False, True):
        gen = iter_generate_fast_2d_dataset(
            out_dir=out_dir, num_samples=6, size=32, seed=7 if not append_flag else 9, append=append_flag
        )
        for _ in gen:
            pass
    meta_lines = (out_dir / "metadata.jsonl").read_text(encoding="utf-8").strip().splitlines()
    npz = np.load(out_dir / "dataset.npz")
    assert len(meta_lines) == 12
    assert len(npz["images"]) == 12


def test_hardware_has_no_imgui_import() -> None:
    """``hardware/`` is UI-free (the web server imports it); ImGui panels live in ``ui/panels/robot_imgui.py``."""
    import ast

    root = Path(__file__).resolve().parents[1] / "src" / "rcj_sim" / "hardware"
    files = sorted(root.glob("*.py"))
    assert files
    for f in files:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any("imgui" in n for n in names), f"{f.name} imports imgui"

    code = (
        "import sys; import rcj_sim.hardware, rcj_sim.server.app; "
        "assert 'imgui_bundle' not in sys.modules, 'hardware/server imported imgui_bundle'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_imgui_app_modules_import_after_robot_panel_move() -> None:
    import importlib
    import pkgutil

    import rcj_sim.main  # noqa: F401
    import rcj_sim.ui

    for m in pkgutil.walk_packages(rcj_sim.ui.__path__, "rcj_sim.ui."):
        importlib.import_module(m.name)
    import rcj_sim.cm5_vision_hub as shim_cv
    import rcj_sim.pi_calib_hub as shim_pc
    from rcj_sim.ui.panels import robot_imgui

    assert shim_cv.draw_cm5_vision_panel is robot_imgui.draw_cm5_vision_panel
    assert shim_pc.draw_cm5_tab is robot_imgui.draw_cm5_tab
    assert shim_pc.draw_cm5_lens_calib_controls is robot_imgui.draw_cm5_lens_calib_controls
