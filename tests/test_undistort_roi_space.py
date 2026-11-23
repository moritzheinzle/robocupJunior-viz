"""Verify that ROI crops are extracted from the connected (undistorted) input image, not raw src_bgr."""

from __future__ import annotations

import cv2
import numpy as np

from rcj_sim.vision.graph import VisionGraph


def test_roi_crop_uses_undistorted_input_not_raw_src_bgr() -> None:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    und = g.add_node("undistort", (200, 0))
    und.params.update({"balance": 0.0, "fov_scale": 0.5, "model": 0})
    thr = g.add_node("threshold", (400, 0))
    thr.params.update({"mode": 0, "thresh": 180})
    cnt = g.add_node("find_contours", (600, 0))
    cnt.params.update({"min_area": 10, "max_area": 50000, "min_circularity": 0.0})
    roi = g.add_node("roi_crop", (800, 0))
    roi.params.update({"pad": 4, "size": 64})
    out = g.add_node("output", (1000, 0))

    g.add_link(src.outputs[0].id, und.inputs[0].id)
    g.add_link(und.outputs[0].id, thr.inputs[0].id)
    g.add_link(thr.outputs[0].id, cnt.inputs[0].id)
    g.add_link(cnt.outputs[0].id, roi.inputs[0].id)
    g.add_link(und.outputs[0].id, roi.inputs[1].id)
    g.add_link(roi.outputs[0].id, out.inputs[0].id)

    # Bright circle off-center so fisheye undistortion shifts its position significantly
    img = np.full((240, 320, 3), 80, dtype=np.uint8)
    cv2.circle(img, (120, 95), 22, (245, 245, 245), -1)

    g.evaluate(img, collect_previews=False, collect_roi_crops=True)
    assert g.last_roi_count >= 1
    assert g.last_rois
    crop = g.last_rois[0]["crop"]
    assert crop.size > 0
    assert float(crop.max()) > 200.0
