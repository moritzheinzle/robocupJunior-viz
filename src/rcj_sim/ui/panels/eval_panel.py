"""Maze Evaluation benchmark runner, SLAM map breakdown, and victim snapshot inspector."""

from __future__ import annotations

from pathlib import Path

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui

from ...maze_evaluator import EvalCombo, default_eval_combos, discover_pipeline_combos
from ...maze_schema import MazeData
from ..components import primary_button
from ..state import UIActions, UIState
from .maze_2d_view import draw_eval_maze_map


def draw_eval_contents(
    maze: MazeData,
    ui_state: UIState,
    actions: UIActions,
    root_dir: Path,
) -> None:
    """Render the Maze Evaluation runner, results table, live SLAM map, and victim breakdown."""
    if not ui_state.eval_combos:
        file_combos = discover_pipeline_combos(root_dir)
        ui_state.eval_combos = file_combos + default_eval_combos()
        ui_state.eval_combo_enabled = [True] * len(file_combos) + [False] * (len(ui_state.eval_combos) - len(file_combos))
        if not file_combos:
            ui_state.eval_combo_enabled = [True] * len(ui_state.eval_combos)

    sess = ui_state.eval_session
    is_running = sess is not None and not getattr(sess, "done", True)
    avail = imgui.get_content_region_avail()
    left_w = min(310.0, max(220.0, avail.x * 0.26))

    if imgui.begin_child("##EvalLeft", (left_w, avail.y), True):
        imgui.text_colored((0.20, 0.72, 0.95, 1.0), f"{fa6.ICON_FA_CHART_LINE}  Maze Evaluation")
        imgui.separator()
        _, ui_state.eval_max_sim_s = imgui.slider_float("Max Time##ev", ui_state.eval_max_sim_s, 10.0, 240.0, "%.0f s")
        _, ui_state.eval_speed = imgui.slider_float("Speed##ev", ui_state.eval_speed, 0.14, 0.40, "%.2f m/s")
        imgui.spacing()
        if is_running:
            c_idx = min(sess.combo_idx + 1, len(sess.combos))
            c_name = sess.combos[min(sess.combo_idx, len(sess.combos) - 1)].name
            frac = (sess.combo_idx + sess.active_step / max(1, sess.total_steps)) / max(1, len(sess.combos))
            imgui.progress_bar(frac, (-1.0, 24.0), f"{c_idx}/{len(sess.combos)}: {c_name}")
            if primary_button("Stop Evaluation", fa6.ICON_FA_STOP, height=28.0, tone="err"):
                actions.cancel_maze_eval = True
        else:
            if primary_button("Run Evaluation", fa6.ICON_FA_PLAY, height=30.0):
                actions.run_maze_eval = True

        imgui.separator()
        imgui.set_next_item_width(-68.0)
        _, ui_state.eval_file_input = imgui.input_text_with_hint("##EvalFileIn", "pipeline.json", ui_state.eval_file_input)
        imgui.same_line()
        if imgui.button("+ File", (62.0, 0.0)) and ui_state.eval_file_input.strip():
            fp = Path(ui_state.eval_file_input.strip())
            if not fp.is_absolute():
                fp = root_dir / fp
            if fp.is_file():
                ui_state.eval_combos.insert(0, EvalCombo(name=f"File: {fp.stem}", preset_idx=-1, file_path=str(fp)))
                ui_state.eval_combo_enabled.insert(0, True)
                ui_state.eval_file_input = ""
        if imgui.small_button("+ Active Vision"):
            ui_state.eval_combos.insert(
                0,
                EvalCombo(
                    name=f"Active Tab ({len(ui_state.eval_combos) + 1})",
                    preset_idx=0,
                    custom_graph=ui_state.vision.graph,
                    target_speed=ui_state.eval_speed,
                ),
            )
            ui_state.eval_combo_enabled.insert(0, True)
        imgui.same_line()
        if imgui.small_button("All"):
            ui_state.eval_combo_enabled = [True] * len(ui_state.eval_combos)
        imgui.same_line()
        if imgui.small_button("None"):
            ui_state.eval_combo_enabled = [False] * len(ui_state.eval_combos)

        imgui.separator()
        for ci, combo in enumerate(ui_state.eval_combos):
            if ci >= len(ui_state.eval_combo_enabled):
                ui_state.eval_combo_enabled.append(True)
            _, ui_state.eval_combo_enabled[ci] = imgui.checkbox(f"{combo.name}##evc_{ci}", ui_state.eval_combo_enabled[ci])
    imgui.end_child()

    imgui.same_line()
    if imgui.begin_child("##EvalRight", (0.0, avail.y), True):
        results = ui_state.eval_results
        if not results and not is_running:
            imgui.text_disabled("Select pipeline(s) on the left and click 'Run Evaluation'.")
        else:
            tflags = imgui.TableFlags_.borders | imgui.TableFlags_.row_bg | imgui.TableFlags_.resizable
            if results:
                tbl_h = min(145.0, max(78.0, avail.y * 0.36))
                if imgui.begin_table("##EvalTable", 6, tflags, (0.0, tbl_h)):
                    for col_name in ("Pipeline", "F1", "TP/FP/FN", "Map %", "Vis ms", "Speed"):
                        imgui.table_setup_column(col_name)
                    imgui.table_headers_row()
                    for ri, r in enumerate(results):
                        imgui.table_next_row()
                        imgui.table_next_column()
                        sel = ri == ui_state.eval_selected_idx
                        if imgui.selectable(f"{r.combo_name}##er_{ri}", sel, imgui.SelectableFlags_.span_all_columns)[0]:
                            ui_state.eval_selected_idx = ri
                        imgui.table_next_column()
                        imgui.text(f"{r.f1:.3f}")
                        imgui.table_next_column()
                        imgui.text(f"{r.tp}/{r.fp}/{r.fn}")
                        imgui.table_next_column()
                        imgui.text(f"{r.coverage_pct:.0f}%")
                        imgui.table_next_column()
                        imgui.text(f"{r.avg_vision_ms:.2f}")
                        imgui.table_next_column()
                        imgui.text(f"{r.speedup:.1f}x")
                    imgui.end_table()

            imgui.separator()
            rem = imgui.get_content_region_avail()
            if rem.y >= 80.0:
                map_w = max(180.0, rem.x * 0.44)
                if imgui.begin_child("##EvalMapView", (map_w, rem.y), True):
                    if is_running and sess.active_robot is not None:
                        ar = sess.active_robot
                        m_title = f"Live Map ({ar._sim_time:.1f}s)"
                        vis_set = ar.visited_tiles
                        dw_dict = {k: list(v) for k, v in ar.discovered_walls.items()}
                        mv_list = ar.mapped_victims
                        live_rpos = (ar.x, ar.z)
                    elif results:
                        ui_state.eval_selected_idx = max(0, min(ui_state.eval_selected_idx, len(results) - 1))
                        sel_r = results[ui_state.eval_selected_idx]
                        m_title = f"Map: {sel_r.combo_name}"
                        vis_set = set(sel_r.visited_tiles)
                        dw_dict = sel_r.discovered_walls
                        mv_list = sel_r.mapped_victims
                        live_rpos = None
                    else:
                        m_title = "Map"
                        vis_set, dw_dict, mv_list, live_rpos = set(), {}, [], None

                    imgui.text(m_title)
                    ui_state.eval_selected_tile = draw_eval_maze_map(
                        maze=maze,
                        visited_tiles=vis_set,
                        discovered_walls=dw_dict,
                        mapped_victims=mv_list,
                        selected_tile=ui_state.eval_selected_tile,
                        live_robot_pos=live_rpos,
                    )
                    if ui_state.eval_selected_tile is not None:
                        st_k = ui_state.eval_selected_tile
                        gt_t = maze.tiles.get(st_k)
                        gt_ws = sorted(s for s, has_w in gt_t.walls.items() if has_w) if gt_t else []
                        disc_ws = sorted(dw_dict.get(st_k, []))
                        imgui.text_disabled(f"Tile {st_k[:2]}: GT={gt_ws} | ToF={disc_ws}")
                imgui.end_child()

                imgui.same_line()
                if imgui.begin_child("##EvalVictimBreakdown", (0.0, rem.y), True):
                    if results:
                        sel_r = results[ui_state.eval_selected_idx]
                        imgui.text(f"Victims ({sel_r.combo_name}):")
                        if sel_r.replay_frames:
                            imgui.same_line()
                            if imgui.small_button("Load Replay in 3D"):
                                actions.load_eval_replay = True
                        v_tbl_h = max(70.0, rem.y - 165.0)
                        if imgui.begin_table("##VictimMatches", 3, tflags, (0.0, v_tbl_h)):
                            for cn in ("Expected", "Detected", "Status"):
                                imgui.table_setup_column(cn)
                            imgui.table_headers_row()
                            for vi, vm in enumerate(sel_r.victim_matches):
                                imgui.table_next_row()
                                imgui.table_next_column()
                                sel_v = vi == ui_state.eval_selected_victim_idx
                                if imgui.selectable(f"{vm['gt']}##vm_{vi}", sel_v, imgui.SelectableFlags_.span_all_columns)[0]:
                                    ui_state.eval_selected_victim_idx = vi
                                imgui.table_next_column()
                                imgui.text(vm["detected"])
                                imgui.table_next_column()
                                st = vm["status"]
                                col = (
                                    (0.25, 0.85, 0.40, 1.0) if st == "MATCH"
                                    else (0.95, 0.75, 0.20, 1.0) if st == "WRONG_TYPE"
                                    else (0.95, 0.30, 0.30, 1.0)
                                )
                                imgui.text_colored(col, st)
                            imgui.end_table()

                        if sel_r.victim_matches:
                            ui_state.eval_selected_victim_idx = max(0, min(ui_state.eval_selected_victim_idx, len(sel_r.victim_matches) - 1))
                            sel_vm = sel_r.victim_matches[ui_state.eval_selected_victim_idx]
                            imgui.separator()
                            if sel_vm.get("pose") is not None:
                                if imgui.button("Jump to 3D Pose##evm"):
                                    actions.jump_to_pose = sel_vm["pose"]
                                imgui.same_line()
                            imgui.text_disabled(f"{sel_vm['status']}: {sel_vm['detected']}")
                            if ui_state.eval_snap_glo > 0 or ui_state.eval_ann_glo > 0:
                                if ui_state.eval_snap_glo > 0:
                                    imgui.image(imgui.ImTextureRef(ui_state.eval_snap_glo), (144.0, 108.0))
                                if ui_state.eval_ann_glo > 0:
                                    if ui_state.eval_snap_glo > 0:
                                        imgui.same_line()
                                    imgui.image(imgui.ImTextureRef(ui_state.eval_ann_glo), (144.0, 108.0))
                    else:
                        imgui.text_disabled("Running...")
                imgui.end_child()
    imgui.end_child()


def draw_eval_workspace(
    win_w: int,
    top_h: float,
    body_h: float,
    maze: MazeData,
    ui_state: UIState,
    actions: UIActions,
    root_dir: Path,
    left_x: float = 0.0,
) -> None:
    """Render the full-body Maze Evaluation workspace."""
    imgui.set_next_window_pos((left_x, top_h), imgui.Cond_.always)
    imgui.set_next_window_size((float(win_w), body_h), imgui.Cond_.always)
    wflags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_collapse
        | imgui.WindowFlags_.no_bring_to_front_on_focus
        | imgui.WindowFlags_.no_docking
    )
    if imgui.begin("##WorkspaceMazeEval", None, wflags):
        draw_eval_contents(maze, ui_state, actions, root_dir)
    imgui.end()
