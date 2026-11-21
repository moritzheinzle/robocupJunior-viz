"""Backward-compatible re-export shim for rcj_sim.render.fisheye_rig."""

from .render.fisheye_rig import (
    AsyncPBOReader,
    DualFisheyeRig,
    FISHEYE_FRAG,
    FISHEYE_VERT,
    FisheyeParams,
    _CUBE_FACES,
    _CUBE_FACE_HALF_DIAG_DEG,
    _SingleFisheyeCam,
    _build_fisheye_lut,
    _eval_kb,
    calibrate_fisheye_from_checkerboards,
    project_victim_bbox_fisheye,
    project_world_point_fisheye,
)

__all__ = [
    "AsyncPBOReader",
    "DualFisheyeRig",
    "FISHEYE_FRAG",
    "FISHEYE_VERT",
    "FisheyeParams",
    "_CUBE_FACES",
    "_CUBE_FACE_HALF_DIAG_DEG",
    "_SingleFisheyeCam",
    "_build_fisheye_lut",
    "_eval_kb",
    "calibrate_fisheye_from_checkerboards",
    "project_victim_bbox_fisheye",
    "project_world_point_fisheye",
]
