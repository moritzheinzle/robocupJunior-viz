"""Core simulation engine, maze schema/generator, kinematics, evaluator, and live API."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # live_api
    "LiveRunServer": (".live_api", "LiveRunServer"),
    "LiveRunState": (".live_api", "LiveRunState"),
    # math3d
    "kelvin_to_rgb": (".math3d", "kelvin_to_rgb"),
    "mat4_identity": (".math3d", "mat4_identity"),
    "mat4_look_at": (".math3d", "mat4_look_at"),
    "mat4_ortho": (".math3d", "mat4_ortho"),
    "mat4_perspective": (".math3d", "mat4_perspective"),
    "mat4_rotate_x": (".math3d", "mat4_rotate_x"),
    "mat4_rotate_y": (".math3d", "mat4_rotate_y"),
    "mat4_rotate_z": (".math3d", "mat4_rotate_z"),
    "mat4_scale": (".math3d", "mat4_scale"),
    "mat4_translate": (".math3d", "mat4_translate"),
    "to_gl": (".math3d", "to_gl"),
    # maze_evaluator
    "EvalCombo": (".maze_evaluator", "EvalCombo"),
    "EvalResult": (".maze_evaluator", "EvalResult"),
    "MazeEvalSession": (".maze_evaluator", "MazeEvalSession"),
    "build_combo_graph": (".maze_evaluator", "build_combo_graph"),
    "build_eval_scene": (".maze_evaluator", "build_eval_scene"),
    "default_eval_combos": (".maze_evaluator", "default_eval_combos"),
    "discover_pipeline_combos": (".maze_evaluator", "discover_pipeline_combos"),
    "evaluate_combinations": (".maze_evaluator", "evaluate_combinations"),
    "run_single_combo_eval": (".maze_evaluator", "run_single_combo_eval"),
    "start_eval_session": (".maze_evaluator", "start_eval_session"),
    "step_eval_session": (".maze_evaluator", "step_eval_session"),
    # maze_generator
    "GeneratorConfig": (".maze_generator", "GeneratorConfig"),
    "generate_rcjmaze_2027": (".maze_generator", "generate_rcjmaze_2027"),
    "maze_data_to_rcjmaze_2027": (".maze_generator", "maze_data_to_rcjmaze_2027"),
    "save_rcjmaze_json": (".maze_generator", "save_rcjmaze_json"),
    # maze_schema
    "CardinalDir": (".maze_schema", "CardinalDir"),
    "EyeShape": (".maze_schema", "EyeShape"),
    "FloorType": (".maze_schema", "FloorType"),
    "MazeData": (".maze_schema", "MazeData"),
    "MazeIndex": (".maze_schema", "MazeIndex"),
    "MazeSettings": (".maze_schema", "MazeSettings"),
    "ObstacleSpec": (".maze_schema", "ObstacleSpec"),
    "SmileyStyle": (".maze_schema", "SmileyStyle"),
    "SpawnSpec": (".maze_schema", "SpawnSpec"),
    "SpeedBumpSpec": (".maze_schema", "SpeedBumpSpec"),
    "TileSpec": (".maze_schema", "TileSpec"),
    "VictimSpec": (".maze_schema", "VictimSpec"),
    "VictimType": (".maze_schema", "VictimType"),
    "load_maze": (".maze_schema", "load_maze"),
    # robot_controller
    "FrontierBFSPolicy": (".robot_controller", "FrontierBFSPolicy"),
    "NavigationPolicy": (".robot_controller", "NavigationPolicy"),
    "PIDSettings": (".robot_controller", "PIDSettings"),
    "ReplayFrame": (".robot_controller", "ReplayFrame"),
    "RobotController": (".robot_controller", "RobotController"),
    "VictimSignalConfig": (".robot_controller", "VictimSignalConfig"),
    "VictimSignalController": (".robot_controller", "VictimSignalController"),
    "WallFollowPolicy": (".robot_controller", "WallFollowPolicy"),
    # victim_presets
    "apply_victim_view_dict": (".victim_presets", "apply_victim_view_dict"),
    "delete_victim_preset": (".victim_presets", "delete_victim_preset"),
    "list_victim_presets": (".victim_presets", "list_victim_presets"),
    "load_last_victim_preset": (".victim_presets", "load_last_victim_preset"),
    "load_victim_preset": (".victim_presets", "load_victim_preset"),
    "save_last_victim_preset": (".victim_presets", "save_last_victim_preset"),
    "save_victim_preset": (".victim_presets", "save_victim_preset"),
    "serialize_victim_view": (".victim_presets", "serialize_victim_view"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
