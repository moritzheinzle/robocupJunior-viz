"""ImGui panels for the CM5 / Raspberry Pi hardware hubs (state and I/O live in ``rcj_sim.hardware``)."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import imgui

from ...fisheye_rig import FisheyeParams
from ...hardware.cm5_vision_hub import (
    RES_LABELS,
    STREAM_MODE_LABELS,
    CM5VisionState,
    deploy_and_compile_cm5_vision,
    push_cm5_vision_mode,
    refresh_remote_cm5_status,
    start_cm5_vision_polling,
    start_remote_cm5_vision,
    stop_cm5_vision_polling,
    stop_remote_cm5_vision,
)
from ...hardware.pi_calib_hub import (
    PiCalibState,
    calibrate_and_apply_pi,
    capture_pi_frame,
    clear_pi_frames,
    deploy_and_start_on_pi,
    push_pi_config,
    send_cm5_system_action,
    start_pi_stream_polling,
    stop_pi_stream_polling,
)
from ...vision.graph import VisionGraph


def draw_aspect_fit_image(
    tex_id: int,
    aspect: float,
    uv0: tuple[float, float] = (0.0, 1.0),
    uv1: tuple[float, float] = (1.0, 0.0),
) -> None:
    """Draw a centered, aspect-ratio-preserving ImGui image filling available region."""
    avail = imgui.get_content_region_avail()
    aw = max(64.0, avail.x)
    ah = max(64.0, avail.y)
    safe_aspect = max(0.05, float(aspect))
    if aw / ah > safe_aspect:
        img_h = ah
        img_w = img_h * safe_aspect
    else:
        img_w = aw
        img_h = img_w / safe_aspect
    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + (aw - img_w) * 0.5)
    imgui.image(imgui.ImTextureRef(tex_id), (img_w, img_h), uv0=uv0, uv1=uv1)


def draw_cm5_vision_panel(
    state: CM5VisionState,
    vision_graph: VisionGraph,
    root_dir: Path,
) -> None:
    """Render the C++20 Vision Streamer (port 8090) management & telemetry UI."""
    avail = imgui.get_content_region_avail()
    left_w = min(400.0, max(310.0, avail.x * 0.33))

    imgui.begin_child("##CM5VisLeft", (left_w, 0.0), imgui.ChildFlags_.borders)
    imgui.text("C++20 Vision Streamer (rcj_vision_stream)")
    imgui.separator()

    _, state.host = imgui.input_text("SSH / Host##cm5v", state.host)
    _, state.port = imgui.input_int("HTTP Port##cm5v", state.port)
    _, state.remote_dir = imgui.input_text("Remote Dir##cm5v", state.remote_dir)

    imgui.separator()
    imgui.text("Deploy & Process Control")
    imgui.begin_disabled(state.busy)
    if imgui.button("Deploy & Compile Vision Graph", (-1, 28.0)):
        deploy_and_compile_cm5_vision(state, vision_graph, root_dir)

    half_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    if imgui.button("Start Streamer##cm5v", (half_w, 26.0)):
        start_remote_cm5_vision(state)
    imgui.pop_style_color(2)
    imgui.same_line()
    imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
    imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
    if imgui.button("Stop Streamer##cm5v", (half_w, 26.0)):
        stop_remote_cm5_vision(state)
    imgui.pop_style_color(2)

    if imgui.button("Refresh Process & Log##cm5v", (-1, 24.0)):
        refresh_remote_cm5_status(state)
    imgui.end_disabled()

    imgui.separator()
    imgui.text("Stream Mode & Camera Args")
    c_mode, state.mode_idx = imgui.combo("Mode##cm5v", state.mode_idx, STREAM_MODE_LABELS)
    if c_mode and state.connected:
        push_cm5_vision_mode(state)
    _, state.cam_idx = imgui.input_int("Cam Index##cm5v", state.cam_idx)
    _, state.res_idx = imgui.combo("Resolution##cm5v", state.res_idx, RES_LABELS)
    _, state.fps = imgui.slider_int("FPS##cm5v", int(state.fps), 5, 60, "%d fps")
    _, state.use_v4l2 = imgui.checkbox("Force V4L2 (--v4l2)##cm5v", state.use_v4l2)

    imgui.separator()
    if not state._polling:
        if imgui.button("Connect Telemetry & Feed##cm5v", (-1, 28.0)):
            start_cm5_vision_polling(state)
    else:
        if imgui.button("Disconnect Telemetry##cm5v", (-1, 28.0)):
            stop_cm5_vision_polling(state)

    imgui.separator()
    badge_col = (0.18, 0.78, 0.45, 1.0) if state.connected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(badge_col, "HTTP: ONLINE" if state.connected else "HTTP: Offline")
    if state.remote_running is not None:
        imgui.same_line()
        rcol = (0.18, 0.78, 0.45, 1.0) if state.remote_running else (0.85, 0.30, 0.30, 1.0)
        imgui.text_colored(rcol, "| Proc: RUNNING" if state.remote_running else "| Proc: STOPPED")

    imgui.text(f"FPS: {state.stream_fps:.1f}   |   Infer: {state.proc_ms:.2f} ms   |   Seq: {state.seq}")
    v_col = (0.20, 0.90, 0.45, 1.0) if state.has_victim else (0.65, 0.65, 0.65, 1.0)
    imgui.text_colored(v_col, f"Victim: {'YES' if state.has_victim else 'NO'}")
    imgui.text(f"CNN: {state.cnn_label or '-'}")
    imgui.text(f"Cognitive: {state.cog_result or '-'}")
    imgui.separator()
    imgui.text_wrapped(state.status_msg)
    imgui.end_child()

    imgui.same_line()

    imgui.begin_child("##CM5VisRight", (0.0, 0.0), imgui.ChildFlags_.borders)
    imgui.text(f"CM5 Vision Output ({state.base_url})")
    imgui.separator()
    ravail = imgui.get_content_region_avail()
    log_h = 150.0
    feed_h = max(120.0, ravail.y - log_h - 10.0)

    imgui.begin_child("##CM5VisFeed", (0.0, feed_h), imgui.ChildFlags_.none)
    if state.mode_idx == 0:
        imgui.text_disabled("Mode is 'json' (zero-JPEG overhead). Switch to 'image' or 'both' to preview frames.")
    elif state.stream_glo == 0:
        imgui.text_disabled("Waiting for /frame.jpg... Click 'Connect Telemetry & Feed'.")
    else:
        draw_aspect_fit_image(state.stream_glo, state.stream_aspect)
    imgui.end_child()

    imgui.separator()
    imgui.text("Latest /result.json & Remote Log:")
    if state.last_json_raw:
        imgui.text_wrapped(state.last_json_raw)
    if state.remote_log:
        imgui.begin_child("##CM5VisLog", (0.0, 0.0), imgui.ChildFlags_.borders)
        imgui.text_unformatted(state.remote_log)
        imgui.end_child()
    imgui.end_child()


def draw_cm5_lens_calib_controls(
    state: PiCalibState,
    fisheye: FisheyeParams,
    calib_json_path: str,
    root_dir: Path,
) -> None:
    """Render live CM5 checkerboard calibration controls inside the 3D Simulator Lens tab."""
    imgui.separator()
    imgui.text("CM5 Live Checkerboard Calibration")
    if not state.connected:
        imgui.text_disabled("CM5 not connected. Connect in the CM5 tab first.")
        return

    badge_col = (0.18, 0.78, 0.45, 1.0) if state.last_detected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(
        badge_col,
        f"Corners: {'FOUND' if state.last_detected else 'Searching...'}  |  Saved: {state.captured_count}",
    )
    _, state.detect_corners = imgui.checkbox("Detect Checkerboard##cm5l", state.detect_corners)
    _, state.cols = imgui.slider_int("Inner Cols##cm5l", state.cols, 4, 15)
    _, state.rows = imgui.slider_int("Inner Rows##cm5l", state.rows, 3, 12)
    _, state.square_mm = imgui.slider_float("Square##cm5l", state.square_mm, 5.0, 60.0, "%.1f mm")
    _, state.model_idx = imgui.combo("Model##cm5l", state.model_idx, ["Fisheye (Kannala-Brandt)", "Pinhole"])
    _, state.detect_overlay = imgui.checkbox("Corner Overlay##cm5l", state.detect_overlay)

    if imgui.button("Capture CM5 Frame", (-1, 26.0)):
        capture_pi_frame(state, root_dir=root_dir, force=False)
    _, state.auto_capture = imgui.checkbox("Auto-Capture##cm5l", state.auto_capture)
    if state.auto_capture:
        _, state.auto_interval_s = imgui.slider_float("Interval##cm5l", state.auto_interval_s, 0.5, 5.0, "%.1f s")

    btn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if imgui.button("Force Capture##cm5l", (btn_w, 24.0)):
        capture_pi_frame(state, root_dir=root_dir, force=True)
    imgui.same_line()
    if imgui.button("Clear Frames##cm5l", (btn_w, 24.0)):
        clear_pi_frames(state, root_dir=root_dir)

    if imgui.button("Calibrate & Apply from CM5", (-1, 28.0)):
        calibrate_and_apply_pi(state, fisheye, root_dir / calib_json_path.strip(), root_dir=root_dir)
    if state.last_rms is not None:
        imgui.text(f"CM5 Calib RMS: {state.last_rms:.4f} px")
    if state.status_msg:
        imgui.text_wrapped(state.status_msg)


def draw_cm5_tab(state: PiCalibState, root_dir: Path) -> None:
    """Render the CM5 workspace (connection/camera settings on left, live stream on right)."""
    avail = imgui.get_content_region_avail()
    left_w = min(380.0, max(300.0, avail.x * 0.30))

    imgui.begin_child("##CM5Left", (left_w, 0.0), imgui.ChildFlags_.borders)
    imgui.text("CM5 Connection & Camera Settings")
    imgui.separator()

    _, state.host = imgui.input_text("SSH / Host##cm5", state.host)
    _, state.port = imgui.input_int("Stream Port##cm5", state.port)
    _, state.remote_dir = imgui.input_text("Remote Dir##cm5", state.remote_dir)

    if imgui.button("Deploy & Start on CM5", (-1, 28.0)):
        deploy_and_start_on_pi(state, root_dir)

    btn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if not state._polling:
        imgui.push_style_color(imgui.Col_.button, (0.14, 0.58, 0.34, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Connect Stream", (btn_w, 26.0)):
            start_pi_stream_polling(state, root_dir=root_dir)
        imgui.pop_style_color(2)
    else:
        imgui.push_style_color(imgui.Col_.button, (0.76, 0.20, 0.20, 1.0))
        imgui.push_style_color(imgui.Col_.text, (1.0, 1.0, 1.0, 1.0))
        if imgui.button("Disconnect", (btn_w, 26.0)):
            stop_pi_stream_polling(state)
        imgui.pop_style_color(2)
    imgui.same_line()
    if imgui.button("Push Settings", (btn_w, 26.0)):
        push_pi_config(state)

    imgui.separator()
    imgui.text("Camera Settings")
    changed = False
    c_cam, state.camera = imgui.combo("Camera##cm5", state.camera, ["Camera 0", "Camera 1"])
    changed |= c_cam
    c_res, state.res_idx = imgui.combo(
        "Resolution##cm5",
        state.res_idx,
        ["640 x 480 (4:3 Full)", "1296 x 972 (4:3 Full)", "2592 x 1944 (4:3 Max)"],
    )
    changed |= c_res
    c_fps, state.target_fps = imgui.slider_int("Target FPS##cm5", int(state.target_fps), 1, 60, "%d fps")
    changed |= c_fps
    c_fmt, state.stream_fmt_idx = imgui.combo(
        "Stream Format##cm5",
        state.stream_fmt_idx,
        ["YUV420 (Lossless)", "MJPEG (Q=95)"],
    )
    changed |= c_fmt
    _, state.detect_corners = imgui.checkbox("Detect Checkerboard##cm5", state.detect_corners)
    c_ov, state.detect_overlay = imgui.checkbox("Corner Overlay##cm5", state.detect_overlay)
    changed |= c_ov

    if changed:
        state.refresh_captured_count(root_dir)
        if state.connected:
            push_pi_config(state)

    imgui.separator()
    badge_col = (0.18, 0.78, 0.45, 1.0) if state.connected else (0.75, 0.55, 0.15, 1.0)
    imgui.text_colored(badge_col, "Status: CONNECTED" if state.connected else "Status: Disconnected")

    if state.connected:
        imgui.separator()
        imgui.text("CM5 Performance & Health")
        if state.cpu_temp_c is not None:
            tcol = (
                (0.18, 0.78, 0.45, 1.0)
                if state.cpu_temp_c < 65.0
                else ((0.95, 0.65, 0.12, 1.0) if state.cpu_temp_c < 78.0 else (0.90, 0.25, 0.25, 1.0))
            )
            imgui.text_colored(tcol, f"CPU Temp: {state.cpu_temp_c:.1f} C")
        imgui.text(f"CPU: {state.cpu_percent:.1f}%  |  Load (1m): {state.cpu_load_1m:.2f}")
        if state.mem_total_mb > 0:
            imgui.text(f"RAM: {state.mem_used_mb} / {state.mem_total_mb} MB")
        imgui.text(f"Stream FPS: {state.stream_fps:.1f} fps")

    imgui.separator()
    imgui.text("CM5 Power & Service")
    if imgui.button("Restart Stream##cm5", (-1, 24.0)):
        send_cm5_system_action(state, "restart_stream")
    pbtn_w = (imgui.get_content_region_avail().x - 8.0) * 0.5
    if state._confirm_power == "reboot":
        imgui.push_style_color(imgui.Col_.button, (0.85, 0.45, 0.10, 1.0))
        if imgui.button("Confirm Reboot?##cm5", (pbtn_w, 26.0)):
            state._confirm_power = ""
            send_cm5_system_action(state, "reboot")
        imgui.pop_style_color()
    else:
        if imgui.button("Reboot CM5##cm5", (pbtn_w, 26.0)):
            state._confirm_power = "reboot"
    imgui.same_line()
    if state._confirm_power == "shutdown":
        imgui.push_style_color(imgui.Col_.button, (0.82, 0.18, 0.18, 1.0))
        if imgui.button("Confirm Shutdown?##cm5", (pbtn_w, 26.0)):
            state._confirm_power = ""
            send_cm5_system_action(state, "shutdown")
        imgui.pop_style_color()
    else:
        if imgui.button("Shutdown CM5##cm5", (pbtn_w, 26.0)):
            state._confirm_power = "shutdown"

    imgui.text_disabled("Once connected, calibrate in 3D Simulator -> Lens,\nor select 'CM5 Cam Left' in Vision -> Source.")
    imgui.text_wrapped(state.status_msg)
    imgui.end_child()

    imgui.same_line()

    imgui.begin_child("##CM5Right", (0.0, 0.0), imgui.ChildFlags_.borders)
    imgui.text(f"CM5 Live Camera Feed ({state.base_url})")
    imgui.separator()
    if state.stream_glo == 0:
        imgui.text_disabled("Waiting for stream frames... Click 'Deploy & Start on CM5' or 'Connect Stream'.")
    else:
        draw_aspect_fit_image(state.stream_glo, state.stream_aspect)
    imgui.end_child()


__all__ = [
    "draw_aspect_fit_image",
    "draw_cm5_lens_calib_controls",
    "draw_cm5_tab",
    "draw_cm5_vision_panel",
]
