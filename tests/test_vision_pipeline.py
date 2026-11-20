"""Tests for the OpenCV Vision Node Graph, logic gates, 32x32 output, caching, and C++ export."""

from __future__ import annotations
import cv2
import numpy as np

from rcj_sim.vision_cpp_export import export_graph_to_cpp
from rcj_sim.vision_pipeline import (
    VISION_PRESETS,
    VisionGraph,
    apply_sensor_noise,
    build_default_smiley_graph,
    build_preset_graph,
)


def _synthetic_smiley() -> np.ndarray:
    syn = np.full((240, 320, 3), 215, dtype=np.uint8)
    cv2.circle(syn, (160, 120), 42, (25, 25, 25), 4)
    cv2.circle(syn, (145, 108), 5, (25, 25, 25), -1)
    cv2.circle(syn, (175, 108), 5, (25, 25, 25), -1)
    cv2.ellipse(syn, (160, 125), (20, 14), 0, 15, 165, (25, 25, 25), 3)
    return syn


def test_all_presets_evaluate() -> None:
    syn = _synthetic_smiley()
    for idx in range(len(VISION_PRESETS)):
        g = build_preset_graph(idx)
        out = g.evaluate(syn)
        assert out.ndim == 3 and out.shape[2] == 3


def test_default_pipeline_outputs_32x32_binary_and_grayscale() -> None:
    syn = _synthetic_smiley()
    g = build_default_smiley_graph()
    out_bin = g.evaluate(syn)
    assert out_bin.shape == (32, 32, 3)
    assert set(np.unique(out_bin)).issubset({0, 255})
    assert g.last_roi_count >= 1

    assert not any(n.op == "smiley_32x32" for n in g.nodes.values())
    for n in reversed(list(g.nodes.values())):
        if n.op == "adaptive_thresh":
            n.bypass = True
            break
    g.mark_dirty()
    out_gray = g.evaluate(syn)
    assert out_gray.shape == (32, 32, 3)
    assert len(np.unique(out_gray)) > 2


def test_logic_gates_and_cycle_rejection() -> None:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    t1 = g.add_node("threshold", (100, 0))
    t2 = g.add_node("threshold", (100, 100))
    t2.params["mode"] = 2
    ag = g.add_node("and_gate", (250, 0))
    ng = g.add_node("not_gate", (380, 0))
    out = g.add_node("output", (500, 0))

    g.add_link(src.outputs[0].id, t1.inputs[0].id)
    g.add_link(src.outputs[0].id, t2.inputs[0].id)
    g.add_link(t1.outputs[0].id, ag.inputs[0].id)
    g.add_link(t2.outputs[0].id, ag.inputs[1].id)
    g.add_link(ag.outputs[0].id, ng.inputs[0].id)
    g.add_link(ng.outputs[0].id, out.inputs[0].id)

    assert g.would_create_cycle(out.id, src.id)
    assert g.add_link(src.inputs[0].id if src.inputs else out.outputs[0].id if out.outputs else t1.outputs[0].id, src.outputs[0].id) is None

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = 255
    res = g.evaluate(img)
    assert int(res.min()) == 255


def test_dirty_cache_and_cpp_export_and_sensor_noise() -> None:
    syn = _synthetic_smiley()
    noisy = apply_sensor_noise(syn, grain_sigma=6.0, jpeg_quality=80)
    assert noisy.shape == syn.shape

    dr_noisy = apply_sensor_noise(
        syn,
        grain_sigma=4.0,
        jpeg_quality=85,
        motion_blur_k=5,
        vignette_strength=0.35,
        chromatic_shift_px=1.5,
    )
    assert dr_noisy.shape == syn.shape
    assert dr_noisy.dtype == syn.dtype
    assert not np.array_equal(dr_noisy, syn)

    g = build_default_smiley_graph()
    out1, r1 = g.evaluate_cached(noisy, frame_key=10)
    out2, r2 = g.evaluate_cached(noisy, frame_key=10)
    assert r1 is True and r2 is False and out1 is out2

    g.mark_dirty()
    _, r3 = g.evaluate_cached(noisy, frame_key=10)
    assert r3 is True

    cpp = export_graph_to_cpp(g)
    assert "cv::Mat run_vision_pipeline(const cv::Mat& src_bgr)" in cpp
    assert "cv::fitEllipse" in cpp
    assert "cv::Size(32, 32)" in cpp


def test_algorithmic_smiley_classifier_node() -> None:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    sa = g.add_node("smiley_algo", (180, 0))
    out = g.add_node("output", (360, 0))
    g.add_link(src.outputs[0].id, sa.inputs[0].id)
    g.add_link(sa.outputs[0].id, out.inputs[0].id)

    for subtype, expected in [("happy", "HAPPY"), ("sad", "SAD"), ("neutral", "NEUTRAL")]:
        img = np.full((32, 32, 3), 240, dtype=np.uint8)
        cv2.circle(img, (16, 16), 13, (20, 20, 20), 2)
        cv2.circle(img, (11, 11), 2, (20, 20, 20), -1)
        cv2.circle(img, (21, 11), 2, (20, 20, 20), -1)
        if subtype == "happy":
            cv2.ellipse(img, (16, 18), (6, 5), 0, 15, 165, (20, 20, 20), 2)
        elif subtype == "sad":
            cv2.ellipse(img, (16, 24), (6, 5), 0, 195, 345, (20, 20, 20), 2)
        else:
            cv2.line(img, (10, 21), (22, 21), (20, 20, 20), 2)
        g.evaluate(img)
        assert sa.last_info == expected


def test_multiple_independent_channel_split_nodes() -> None:
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    cs0 = g.add_node("channel_split", (160, 0))
    cs1 = g.add_node("channel_split", (160, 120))
    cs2 = g.add_node("channel_split", (160, 240))
    cs0.params["channel"] = 0
    cs1.params["channel"] = 1
    cs2.params["channel"] = 2
    assert cs0.params is not cs1.params and cs1.params is not cs2.params

    bw = g.add_node("bitwise", (340, 60))
    bw.params["op"] = 2  # OR
    out = g.add_node("output", (500, 60))
    g.add_link(src.outputs[0].id, cs0.inputs[0].id)
    g.add_link(src.outputs[0].id, cs1.inputs[0].id)
    g.add_link(src.outputs[0].id, cs2.inputs[0].id)
    g.add_link(cs0.outputs[0].id, bw.inputs[0].id)
    g.add_link(cs2.outputs[0].id, bw.inputs[1].id)
    g.add_link(bw.outputs[0].id, out.inputs[0].id)

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    img[:, :, 0] = 10
    img[:, :, 1] = 50
    img[:, :, 2] = 200
    res = g.evaluate(img)
    assert int(res.mean()) == (10 | 200)


def test_modular_64x64_roi_and_separate_basic_nodes() -> None:
    syn = _synthetic_smiley()
    g = build_preset_graph(6)  # Modular ROI 64x64 (Separate Nodes)
    out = g.evaluate(syn)
    assert out.shape[:2] == (64, 64)
    assert g.last_roi_count >= 1
    assert int(out[0, 0, 0]) == 255 and int(out[63, 63, 0]) == 255

    # Compose resize + invert separately
    g2 = VisionGraph()
    src = g2.add_node("source", (0, 0))
    rs = g2.add_node("resize", (160, 0))
    rs.params.update({"preset": 1})  # 64x64
    inv = g2.add_node("invert", (320, 0))
    out_n = g2.add_node("output", (480, 0))
    g2.add_link(src.outputs[0].id, rs.inputs[0].id)
    g2.add_link(rs.outputs[0].id, inv.inputs[0].id)
    g2.add_link(inv.outputs[0].id, out_n.inputs[0].id)

    white = np.full((120, 120, 3), 255, dtype=np.uint8)
    res = g2.evaluate(white)
    assert res.shape == (64, 64, 3)
    assert int(res.max()) == 0


def test_undistort_calib_node() -> None:
    from rcj_sim.fisheye_rig import FisheyeParams

    g = VisionGraph()
    g.active_calib = FisheyeParams(fov_deg=160.0, k1=-0.08, k2=0.02)
    src = g.add_node("source", (0, 0))
    ud = g.add_node("undistort", (180, 0))
    ud.params.update({"balance": 0.2, "fov_scale": 1.0, "model": 0})
    out = g.add_node("output", (360, 0))
    g.add_link(src.outputs[0].id, ud.inputs[0].id)
    g.add_link(ud.outputs[0].id, out.inputs[0].id)

    grid = np.full((120, 160, 3), 240, dtype=np.uint8)
    cv2.rectangle(grid, (20, 20), (140, 100), (20, 20, 20), 2)
    res = g.evaluate(grid)
    assert res.shape == grid.shape
    assert not np.array_equal(res, grid)
    assert "FOV=160" in ud.last_info


def test_vision_state_multitab_prototyping() -> None:
    from rcj_sim.vision_ui import VisionState

    vs = VisionState()
    assert len(vs.tabs) == 1
    vs.source_mode = 4
    t2 = vs.add_tab(clone_current=True)
    assert len(vs.tabs) == 2
    assert vs.active_tab_idx == 1
    assert t2.source_mode == 4
    assert t2.graph is not vs.tabs[0].graph
    vs.source_mode = 0
    assert vs.tabs[0].source_mode == 4
    vs.close_tab(1)
    assert len(vs.tabs) == 1
    assert vs.source_mode == 4


def test_cognitive_rings_ray_sampler_node() -> None:
    from rcj_sim.maze_schema import VictimSpec
    from rcj_sim.textures import generate_victim_pbr

    cases = [
        (["#388e3c", "#212121", "#d32f2f", "#1976d2", "#fbc02d"], "UNHARMED (0)"),  # +1 -2 -1 +2 +0 = 0
        (["#212121", "#212121", "#fbc02d", "#1976d2", "#212121"], "STABLE (1)"),    # wait: let's check exact sum!
    ]
    # Exact 2027 ring sums: black=-2, red=-1, yellow=0, green=1, blue=2 (outer to inner in generate_victim_pbr)
    cases = [
        (["#388e3c", "#212121", "#d32f2f", "#1976d2", "#fbc02d"], "UNHARMED (0)"),  # +1 -2 -1 +2 +0 = 0
        (["#388e3c", "#388e3c", "#fbc02d", "#d32f2f", "#388e3c"], "HARMED (2)"),    # +1 +1 +0 -1 +1 = 2
        (["#388e3c", "#fbc02d", "#fbc02d", "#fbc02d", "#fbc02d"], "STABLE (1)"),    # +1 +0 +0 +0 +0 = 1
        (["#fbc02d"], "UNHARMED (0)"),                                              # 1-ring solid yellow = 0
        (["#388e3c"], "STABLE (1)"),                                                # 1-ring solid green = +1
        (["#388e3c", "#fbc02d"], "STABLE (1)"),                                     # 2-ring green+yellow = +1
    ]
    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    cog = g.add_node("cognitive_rings", (180, 0))
    out = g.add_node("output", (360, 0))
    g.add_link(src.outputs[0].id, cog.inputs[0].id)
    g.add_link(cog.outputs[0].id, out.inputs[0].id)

    for rings, expected in cases:
        v = VictimSpec(id="cog_test", col=0, row=0, wall_side="north", type="cognitive", subtype="harmed", rings=rings)
        rgba = generate_victim_pbr(v, size=256).albedo
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        g.evaluate(bgr)
        assert expected in cog.last_info, f"Expected {expected}, got {cog.last_info}"


def test_tiny_cnn_train_onnx_export_benchmark_and_vision_node(tmp_path) -> None:
    import torch
    from rcj_sim.cnn_trainer import (
        TinySmileyCNN,
        benchmark_onnx_on_arrays,
        export_tiny_cnn_onnx,
    )

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n_per = 16
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for _ in range(n_per):
        img_h = np.zeros((32, 32), dtype=np.float32)
        cv2.circle(img_h, (16, 9), 5, 1.0, -1)
        xs.append(np.clip(img_h + rng.normal(0.0, 0.03, (32, 32)).astype(np.float32), 0.0, 1.0))
        ys.append(0)

        img_s = np.zeros((32, 32), dtype=np.float32)
        cv2.circle(img_s, (16, 23), 5, 1.0, -1)
        xs.append(np.clip(img_s + rng.normal(0.0, 0.03, (32, 32)).astype(np.float32), 0.0, 1.0))
        ys.append(1)

    x_arr = np.stack(xs, axis=0)
    y_arr = np.array(ys, dtype=np.int64)

    model = TinySmileyCNN(num_classes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    x_t = torch.from_numpy(x_arr).unsqueeze(1)
    y_t = torch.from_numpy(y_arr)
    model.train()
    for _ in range(15):
        opt.zero_grad()
        loss = loss_fn(model(x_t), y_t)
        loss.backward()
        opt.step()

    out_onnx = tmp_path / "smiley_32x32.onnx"
    export_tiny_cnn_onnx(model, out_onnx, ["happy", "sad"], 32)
    assert out_onnx.is_file()
    assert out_onnx.with_suffix(".labels.json").is_file()

    bench = benchmark_onnx_on_arrays(out_onnx, x_arr, y_arr, ["happy", "sad"], 32)
    assert bench["accuracy"] >= 0.9
    assert len(bench["per_class"]) == 2

    g = VisionGraph()
    src = g.add_node("source", (0, 0))
    clf = g.add_node("onnx_classifier", (180, 0))
    clf.params["onnx_path"] = str(out_onnx)
    clf.params["conf_thresh"] = 0.5
    out = g.add_node("output", (360, 0))
    g.add_link(src.outputs[0].id, clf.inputs[0].id)
    g.add_link(clf.outputs[0].id, out.inputs[0].id)

    happy_bgr = cv2.cvtColor((x_arr[0] * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    res = g.evaluate(happy_bgr)
    assert res is not None
    assert "happy" in clf.last_info, f"Expected 'happy' in {clf.last_info}"


def test_preset8_topo_order_runs_onnx_before_cognitive_rings(tmp_path) -> None:
    import torch
    from rcj_sim.cnn_trainer import TinySmileyCNN, export_tiny_cnn_onnx
    from rcj_sim.maze_schema import VictimSpec
    from rcj_sim.textures import generate_victim_pbr
    from rcj_sim.vision_pipeline import build_preset_graph

    model = TinySmileyCNN(num_classes=2, input_size=32)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Bias output strongly toward class 0 ("cognitive")
        model.head[-1].bias[0] = 5.0
        model.head[-1].bias[1] = -5.0

    out_onnx = tmp_path / "cog_first.onnx"
    export_tiny_cnn_onnx(model, out_onnx, ["cognitive", "happy"], 32)

    g = build_preset_graph(8)
    for n in g.nodes.values():
        if n.op == "onnx_classifier":
            n.params["onnx_path"] = str(out_onnx)
            n.params["conf_thresh"] = 0.5

    # Verify onnx_classifier precedes cognitive_rings in topological evaluation order
    order = [g.nodes[nid].op for nid in g._topo_order()]
    assert order.index("onnx_classifier") < order.index("cognitive_rings")

    v = VictimSpec(id="y", col=0, row=0, wall_side="north", type="cognitive", subtype="unharmed", rings=["#fbc02d"])
    bgr = cv2.cvtColor(generate_victim_pbr(v, size=256).albedo, cv2.COLOR_RGBA2BGR)
    g.evaluate(bgr)
    cog_node = next(n for n in g.nodes.values() if n.op == "cognitive_rings")
    assert "UNHARMED (0)" in cog_node.last_info, f"Expected UNHARMED (0), got {cog_node.last_info}"


def test_cpp_export_full_cognitive_and_cm5_streamer_present():
    from pathlib import Path
    from rcj_sim.vision_cpp_export import export_graph_to_cpp

    g = build_preset_graph(8)
    cpp = export_graph_to_cpp(g)
    for token in ("PipelineResult", "run_vision_pipeline_ex", "cv::dnn::readNetFromONNX", "cv::Canny", "cv::floodFill", "CNN: "):
        assert token in cpp, f"Missing {token} in exported C++"

    root = Path(__file__).resolve().parent.parent
    streamer = root / "cm5" / "rcj_vision_stream.cpp"
    build_sh = root / "cm5" / "build_and_run.sh"
    assert streamer.exists() and build_sh.exists()
    s_txt = streamer.read_text(encoding="utf-8")
    assert "/result.json" in s_txt and "/stream.mjpg" in s_txt and "/config?mode=" in s_txt
    assert "blobFromImages" in cpp and "ell_f" in cpp


def test_resnet_tiny_cnn_64x64_otsu_export_and_batch_infer(tmp_path):
    from rcj_sim.cnn_trainer import ResNetTinyCNN, export_tiny_cnn_onnx

    model = ResNetTinyCNN(num_classes=5, input_size=64)
    out_onnx = tmp_path / "resnet64_otsu.onnx"
    export_tiny_cnn_onnx(
        model,
        out_onnx,
        ["cognitive", "happy", "neutral", "sad", "unknown"],
        input_size=64,
        arch="resnet_tiny",
        preprocess="otsu",
    )
    net = cv2.dnn.readNetFromONNX(str(out_onnx))
    # Verify dynamic batch (3 ROIs x 1 x 64 x 64) works in OpenCV cv::dnn
    net.setInput(np.zeros((3, 1, 64, 64), dtype=np.float32))
    out = net.forward()
    assert out.shape == (3, 5)


def test_audit_regressions_cognitive_64x64_cpp_and_live_api(tmp_path):
    import json as _json
    import urllib.request
    import urllib.error
    from rcj_sim.dataset_exporter import generate_fast_2d_dataset
    from rcj_sim.dataset_explorer import DatasetExplorerState, load_dataset
    from rcj_sim.live_api import LiveRunServer
    from pathlib import Path
    from rcj_sim.maze_generator import maze_data_to_rcjmaze_2027
    from rcj_sim.maze_schema import load_maze
    from rcj_sim.vision_cpp_export import export_graph_to_cpp
    from rcj_sim.vision_pipeline import VisionGraph, build_preset_graph

    # 1. 5-class Fast 2D cognitive targets generate all 1..5 ring counts & 64x64 is preserved on load
    ds_dir = tmp_path / "ds64"
    res = generate_fast_2d_dataset(ds_dir, num_samples=25, size=64, class_preset_idx=1, seed=7)
    assert res["size"] == 64
    kinds = {
        _json.loads(ln)["subtype"]
        for ln in (ds_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    assert all(f"cognitive_{k}rings" in kinds for k in range(1, 6)), f"Missing ring counts: {kinds}"

    st = DatasetExplorerState(dataset_dir=str(ds_dir))
    load_dataset(st, tmp_path)
    assert len(st.samples) == 25
    assert st.samples[0].image_u8.shape == (64, 64)

    # 2. C++ export safety & parity checks
    cpp = export_graph_to_cpp(build_preset_graph(8))
    assert "#pragma once" in cpp
    assert "0.725f" in cpp
    assert "copyMakeBorder" in cpp
    assert "src_bgr.empty()" in cpp

    # 3. Pin-type validation rejects contours -> image links
    g = VisionGraph()
    n_cnt = g.add_node("find_contours", (100, 100))
    n_out = g.add_node("output", (300, 100))
    assert g.add_link(n_cnt.outputs[0].id, n_out.inputs[0].id) is None

    # 4. maze_data_to_rcjmaze_2027 no longer raises NameError
    exported = maze_data_to_rcjmaze_2027(load_maze(Path("assets/practice-2027.rcjmaze.json")))
    assert "ceiling_clearance_mm" in exported["metadata"]

    # 5. LiveRunServer rejects malformed JSON with HTTP 400 instead of crashing
    srv = LiveRunServer(port=0)
    port = srv.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/run/pose", data=b"{bad", method="POST")
        try:
            urllib.request.urlopen(req, timeout=2.0)
            assert False, "Expected HTTP 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        srv.stop()

    # 6. Cognitive ray-sampler preserves 5 distinct rings (KRYBG) without duplicating R
    from rcj_sim.maze_schema import VictimSpec
    from rcj_sim.textures import generate_victim_pbr
    v5 = VictimSpec(
        id="krybg", col=0, row=0, wall_side="north",
        type="cognitive", subtype="stable",
        rings=["black", "red", "yellow", "blue", "green"],
    )
    bgr5 = cv2.cvtColor(generate_victim_pbr(v5, size=256).albedo, cv2.COLOR_RGBA2BGR)
    g5 = VisionGraph()
    src5 = g5.add_node("source", (0, 0))
    cog5 = g5.add_node("cognitive_rings", (220, 120))
    cog5.params["only_when_cognitive"] = False
    out5 = g5.add_node("output", (440, 120))
    g5.add_link(src5.outputs[0].id, cog5.inputs[0].id)
    g5.add_link(cog5.outputs[0].id, out5.inputs[0].id)
    g5.evaluate(bgr5)
    assert "[KRYBG]" in cog5.last_info, f"Expected [KRYBG], got {cog5.last_info}"
