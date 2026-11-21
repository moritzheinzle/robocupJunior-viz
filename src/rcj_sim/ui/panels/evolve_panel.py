"""Genetic Vision Evolver (CGP) workspace dashboard with live ImPlot telemetry and Pareto explorer."""

from __future__ import annotations

from dataclasses import dataclass, field, fields as dc_fields
import inspect
from pathlib import Path
from typing import Any

from imgui_bundle import icons_fontawesome_6 as fa6
from imgui_bundle import imgui, implot
import numpy as np

from ..components import (
    badge,
    bold_font,
    mono_font,
    primary_button,
    prop_grid,
    prop_row,
    section_card,
    stat_row,
    toggle_pill,
)
from ..theme import get_palette

TARGET_MODES = ["ROI-Finder", "End-to-End Detector"]
BENCHMARK_MODES = ["Fast 3D Pack", "Cached Maze Run", "Instant Synthetic"]


@dataclass
class EvolveUIState:
    backend_idx: int = 0
    target_mode_idx: int = 0
    benchmark_mode_idx: int = 0
    num_samples: int = 24
    maze_sim_s: float = 25.0
    pop_size: int = 20
    generations: int = 40
    cgp_nodes: int = 12
    mutation_rate: float = 0.22
    elitism: int = 3
    seed_from_active: bool = True
    latency_weight: float = 0.015
    complexity_weight: float = 0.008
    holdout_frac: float = 0.20
    workers: int = 4
    session: Any = None
    samples: list[Any] = field(default_factory=list)
    preview_sample_idx: int = 0
    preview_tex_glo: int = 0
    preview_info: str = ""
    selected_pareto_idx: int = -1
    status_msg: str = "Build a benchmark pack, then start CGP evolution."
    request_build_benchmark: bool = False
    request_load_champion: bool = False
    request_export_cpp: bool = False
    request_save_json: bool = False


def _resolve_evolve_state(ui_state: Any) -> EvolveUIState:
    if isinstance(ui_state, EvolveUIState):
        return ui_state
    ev = getattr(ui_state, "evolve", None)
    if ev is None:
        ev = EvolveUIState()
        try:
            setattr(ui_state, "evolve", ev)
        except Exception:
            pass
    return ev


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return default
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    metrics = getattr(obj, "metrics", None)
    if metrics is not None and metrics is not obj:
        for n in names:
            v = getattr(metrics, n, None)
            if v is not None:
                return v
    return default


def _extract_session_snapshot(session: Any, fallback_gens: int) -> dict[str, Any]:
    """Defensively extract telemetry from a GeneticEvolverSession or snapshot dict."""
    out: dict[str, Any] = {
        "running": False,
        "paused": False,
        "done": False,
        "generation": 0,
        "total_generations": max(1, fallback_gens),
        "best_f1": 0.0,
        "holdout_f1": 0.0,
        "latency_ms": 0.0,
        "active_nodes": 0,
        "evals_per_s": 0.0,
        "best_curve": [],
        "mean_curve": [],
        "holdout_curve": [],
        "pareto": [],
        "population": [],
        "champion": None,
        "status_msg": "",
    }
    if session is None:
        return out

    snap: Any = session
    snap_fn = getattr(session, "snapshot", None)
    if callable(snap_fn):
        try:
            snap = snap_fn()
        except Exception:
            snap = session

    out["running"] = bool(_get_field(snap, "running", "is_running", default=getattr(session, "running", False)))
    out["paused"] = bool(_get_field(snap, "paused", "is_paused", default=getattr(session, "paused", False)))
    out["done"] = bool(_get_field(snap, "done", "finished", default=getattr(session, "done", False)))
    out["generation"] = _safe_int(_get_field(snap, "generation", "gen", "current_gen", default=0))
    out["total_generations"] = max(
        1,
        _safe_int(_get_field(snap, "total_generations", "max_generations", "generations", default=fallback_gens)),
    )
    out["evals_per_s"] = _safe_float(_get_field(snap, "evals_per_sec", "evals_per_s", "throughput", default=0.0))
    out["status_msg"] = str(_get_field(snap, "status_msg", "status", default="") or "")

    # History curves (support either separate lists or list of per-gen dicts/objects)
    best_c = _get_field(snap, "best_f1_history", "best_history", "best_f1_curve", default=None)
    mean_c = _get_field(snap, "mean_f1_history", "mean_history", "mean_f1_curve", default=None)
    hold_c = _get_field(snap, "holdout_f1_history", "holdout_history", "holdout_f1_curve", default=None)
    hist = _get_field(snap, "history", "gen_history", default=None)

    if best_c is not None:
        out["best_curve"] = [_safe_float(v) for v in best_c]
        out["mean_curve"] = [_safe_float(v) for v in (mean_c or [])]
        out["holdout_curve"] = [_safe_float(v) for v in (hold_c or [])]
    elif hist:
        bc, mc, hc = [], [], []
        for h in hist:
            bc.append(_safe_float(_get_field(h, "best_f1", "best_fitness", "best", default=0.0)))
            mc.append(_safe_float(_get_field(h, "mean_f1", "avg_f1", "mean_fitness", "mean", default=0.0)))
            hv = _get_field(h, "holdout_f1", "val_f1", "holdout", default=None)
            if hv is not None:
                hc.append(_safe_float(hv))
        out["best_curve"] = bc
        out["mean_curve"] = mc
        out["holdout_curve"] = hc

    pareto = _get_field(snap, "pareto_front", "pareto", default=None)
    if pareto is not None:
        out["pareto"] = list(pareto)

    pop = _get_field(snap, "population_results", "population", "latest_results", default=None)
    if pop is not None:
        out["population"] = list(pop)

    champ = _get_field(snap, "champion", "best_individual", "best_result", default=None)
    if champ is None and out["pareto"]:
        champ = max(out["pareto"], key=lambda r: _safe_float(_get_field(r, "f1", "train_f1", "fitness", default=0.0)))
    out["champion"] = champ

    if champ is not None:
        m = _get_field(champ, "metrics", default=None) or champ
        out["best_f1"] = _safe_float(_get_field(m, "train_f1", "f1", "score", "fitness", default=0.0))
        out["holdout_f1"] = _safe_float(_get_field(m, "val_f1", "holdout_f1", default=0.0))
        out["latency_ms"] = _safe_float(_get_field(m, "avg_ms", "latency_ms", "avg_latency_ms", "ms", default=0.0))
        c_ops = _get_field(champ, "active_ops", default=None)
        if isinstance(c_ops, (list, tuple)):
            out["active_nodes"] = len(c_ops)
        else:
            genome = _get_field(champ, "genome", default=None)
            if genome is not None and callable(getattr(genome, "active_ops", None)):
                try:
                    out["active_nodes"] = len(genome.active_ops())
                except Exception:
                    out["active_nodes"] = _safe_int(_get_field(m, "active_nodes", "num_active_nodes", default=0))
            else:
                out["active_nodes"] = _safe_int(_get_field(m, "active_nodes", "num_active_nodes", default=0))
    else:
        out["best_f1"] = _safe_float(_get_field(snap, "best_f1", default=out["best_curve"][-1] if out["best_curve"] else 0.0))
        out["holdout_f1"] = _safe_float(_get_field(snap, "holdout_f1", default=out["holdout_curve"][-1] if out["holdout_curve"] else 0.0))
        out["latency_ms"] = _safe_float(_get_field(snap, "best_latency_ms", "latency_ms", default=0.0))
        out["active_nodes"] = _safe_int(_get_field(snap, "active_nodes", default=0))

    return out


def _start_evolution_session(evolve: EvolveUIState, ui_state: Any) -> None:
    """Start the selected pluggable EvolutionBackend via EvolutionRunner."""
    if not evolve.samples:
        evolve.status_msg = "Build a benchmark pack before starting evolution."
        return

    try:
        from ...evolution import EvolutionConfig, EvolutionRunner, get_backend, list_backends
    except Exception as exc:
        evolve.status_msg = f"Evolution backend unavailable: {exc}"
        return

    backends = list_backends()
    b_idx = max(0, min(evolve.backend_idx, len(backends) - 1))
    backend_name, backend_label, _ = backends[b_idx]
    target_str = "roi_finder" if evolve.target_mode_idx == 0 else "end_to_end"

    cfg = EvolutionConfig(
        backend_name=backend_name,
        target_mode=target_str,
        population_size=int(evolve.pop_size),
        max_generations=int(evolve.generations),
        num_nodes=int(evolve.cgp_nodes),
        elite_count=int(evolve.elitism),
        mutation_rate=float(evolve.mutation_rate),
        latency_weight=float(evolve.latency_weight),
        complexity_weight=float(evolve.complexity_weight),
        workers=int(evolve.workers),
    )

    seed_graph = None
    if evolve.seed_from_active:
        vis = getattr(ui_state, "vision", None)
        seed_graph = getattr(vis, "graph", None)

    try:
        backend = get_backend(backend_name)
        runner = EvolutionRunner(backend=backend, samples=evolve.samples, cfg=cfg, seed_graph=seed_graph)
        runner.start()
        evolve.session = runner
        evolve.selected_pareto_idx = -1
        evolve.status_msg = f"Running {backend_label} ({TARGET_MODES[evolve.target_mode_idx]}, {len(evolve.samples)} samples)"
    except Exception as exc:
        evolve.status_msg = f"Failed to start evolution: {exc}"


def _op_tone(op_name: str) -> str:
    low = op_name.lower()
    if any(k in low for k in ("blur", "gauss", "median", "bilateral", "clahe", "gray", "hsv", "lab", "norm", "gamma", "resize")):
        return "info"
    if any(k in low for k in ("thresh", "otsu", "canny", "sobel", "laplac", "morph", "erode", "dilate", "open", "close", "mask", "inrange")):
        return "teal"
    if any(k in low for k in ("contour", "roi", "bbox", "blob", "crop", "find", "detect", "hough", "rect")):
        return "accent"
    if any(k in low for k in ("cnn", "onnx", "classify", "score", "filter", "nms", "victim", "out")):
        return "ok"
    return "warn"


def _extract_active_ops(individual: Any) -> list[str]:
    if individual is None:
        return []
    direct = _get_field(individual, "active_ops", default=None)
    if isinstance(direct, (list, tuple)):
        return [str(x) for x in direct]
    genome = _get_field(individual, "genome", default=None)
    if genome is None:
        return []
    active_fn = getattr(genome, "active_ops", None)
    if not callable(active_fn):
        return []
    try:
        raw_ops = active_fn() or []
    except Exception:
        return []
    ops: list[str] = []
    for item in raw_ops:
        if isinstance(item, str):
            ops.append(item)
        else:
            name = _get_field(item, "op_type", "op", "name", "label", default=None)
            ops.append(str(name) if name is not None else str(item))
    return ops


def _draw_left_column(evolve: EvolveUIState, snap: dict[str, Any], ui_state: Any) -> None:
    pal = get_palette()
    is_running = snap["running"] and not snap["done"]
    is_paused = snap["paused"]

    # 1. Benchmark Pack Card
    with section_card("Benchmark Pack", fa6.ICON_FA_DATABASE, id_suffix="ev_bench") as opened:
        if opened:
            with prop_grid("ev_bench_grid", 0.44):
                prop_row("Mode", "Source of labeled frames used for CGP fitness evaluation.")
                _, evolve.benchmark_mode_idx = imgui.combo(
                    "##ev_bmode", evolve.benchmark_mode_idx, BENCHMARK_MODES
                )

                if evolve.benchmark_mode_idx == 1:
                    prop_row("Sim Time", "Autonomous maze run duration cached into benchmark frames.")
                    _, evolve.maze_sim_s = imgui.slider_float(
                        "##ev_sim_s", evolve.maze_sim_s, 5.0, 120.0, "%.0f s"
                    )
                else:
                    prop_row("Samples", "Number of labeled victim/negative frames to generate.")
                    _, evolve.num_samples = imgui.slider_int(
                        "##ev_nsamp", evolve.num_samples, 8, 96
                    )

                prop_row("Holdout %", "Fraction of samples held out for generalization F1.")
                hold_pct = evolve.holdout_frac * 100.0
                changed_h, hold_pct = imgui.slider_float("##ev_hold", hold_pct, 0.0, 40.0, "%.0f%%")
                if changed_h:
                    evolve.holdout_frac = max(0.0, min(0.5, hold_pct / 100.0))

            imgui.spacing()
            if primary_button("Build Benchmark", fa6.ICON_FA_HAMMER, height=30.0, tone="teal"):
                evolve.request_build_benchmark = True
                evolve.status_msg = f"Building {BENCHMARK_MODES[evolve.benchmark_mode_idx]}..."

            imgui.spacing()
            n_samp = len(evolve.samples)
            if n_samp > 0:
                badge(f"{n_samp} samples ready", tone="ok", icon=fa6.ICON_FA_CHECK)
            else:
                badge("0 samples ready", tone="warn", icon=fa6.ICON_FA_TRIANGLE_EXCLAMATION)

    # 2. Evolution Control Card
    with section_card("Evolution Control", fa6.ICON_FA_DNA, id_suffix="ev_ctrl") as opened:
        if opened:
            from ...evolution import list_backends

            backends = list_backends()
            b_labels = [disp for _, disp, _ in backends] or ["Staged ROI CGP + NSGA-II"]
            evolve.backend_idx = max(0, min(evolve.backend_idx, len(b_labels) - 1))
            with prop_grid("ev_ctrl_grid", 0.44):
                prop_row("Optimizer", "Pluggable EvolutionBackend (see docs/EVOLUTION_BACKEND.md).")
                _, evolve.backend_idx = imgui.combo("##ev_bopt", evolve.backend_idx, b_labels)
                prop_row("Target Mode", "ROI-Finder evolves bounding-box IoU/F1; End-to-End evolves full classification.")
                _, evolve.target_mode_idx = imgui.combo(
                    "##ev_tmode", evolve.target_mode_idx, TARGET_MODES
                )

            imgui.spacing()
            if not is_running:
                if primary_button("Start Evolution", fa6.ICON_FA_PLAY, height=34.0, tone="accent"):
                    _start_evolution_session(evolve, ui_state)
            else:
                half_w = max(80.0, (imgui.get_content_region_avail().x - 8.0) * 0.5)
                if is_paused:
                    if primary_button("Resume", fa6.ICON_FA_PLAY, width=half_w, height=30.0, tone="ok"):
                        sess = evolve.session
                        if callable(getattr(sess, "resume", None)):
                            sess.resume()
                        elif sess is not None and hasattr(sess, "paused"):
                            sess.paused = False
                        evolve.status_msg = "Evolution resumed."
                else:
                    if primary_button("Pause", fa6.ICON_FA_PAUSE, width=half_w, height=30.0, tone="warn"):
                        sess = evolve.session
                        if callable(getattr(sess, "pause", None)):
                            sess.pause()
                        elif sess is not None and hasattr(sess, "paused"):
                            sess.paused = True
                        evolve.status_msg = "Evolution paused."

                imgui.same_line(spacing=8.0)
                if primary_button("Stop", fa6.ICON_FA_STOP, width=half_w, height=30.0, tone="err"):
                    sess = evolve.session
                    if callable(getattr(sess, "stop", None)):
                        sess.stop()
                    elif callable(getattr(sess, "cancel", None)):
                        sess.cancel()
                    evolve.status_msg = "Evolution stopped."

                imgui.spacing()
                if primary_button("Mutation Burst", fa6.ICON_FA_BOLT, height=28.0, tone="info"):
                    sess = evolve.session
                    burst_fn = (
                        getattr(sess, "mutation_burst", None)
                        or getattr(sess, "trigger_mutation_burst", None)
                        or getattr(sess, "boost_mutation", None)
                    )
                    if callable(burst_fn):
                        burst_fn()
                        evolve.status_msg = "Injected mutation burst to escape local optimum."
                    else:
                        evolve.status_msg = "Mutation burst requested."

            imgui.spacing()
            gen = snap["generation"]
            tot = max(1, snap["total_generations"])
            frac = max(0.0, min(1.0, float(gen) / float(tot)))
            imgui.progress_bar(frac, (-1.0, 20.0), f"Gen {gen} / {tot}")

            status = snap["status_msg"] or evolve.status_msg
            if status:
                imgui.spacing()
                imgui.push_style_color(imgui.Col_.text, pal.text_muted)
                imgui.text_wrapped(status)
                imgui.pop_style_color()

    # 3. CGP Hyperparameters Card (Collapsible Progressive Disclosure)
    with section_card(
        "CGP Hyperparameters",
        fa6.ICON_FA_SLIDERS,
        id_suffix="ev_hyper",
        collapsible=True,
        default_open=False,
    ) as opened:
        if opened:
            with prop_grid("ev_hyper_grid", 0.48):
                prop_row("Population", "Individuals evaluated per generation.")
                _, evolve.pop_size = imgui.slider_int("##ev_pop", evolve.pop_size, 6, 80)

                prop_row("Generations", "Total evolutionary generations to run.")
                _, evolve.generations = imgui.slider_int("##ev_gens", evolve.generations, 5, 200)

                prop_row("CGP Nodes", "Maximum functional nodes in each Cartesian graph.")
                _, evolve.cgp_nodes = imgui.slider_int("##ev_nodes", evolve.cgp_nodes, 4, 32)

                prop_row("Mutation Rate", "Per-gene mutation probability.")
                _, evolve.mutation_rate = imgui.slider_float(
                    "##ev_mut", evolve.mutation_rate, 0.02, 0.80, "%.2f"
                )

                prop_row("Elitism", "Top individuals preserved unchanged each generation.")
                max_elite = max(1, min(10, evolve.pop_size - 1))
                evolve.elitism = min(evolve.elitism, max_elite)
                _, evolve.elitism = imgui.slider_int("##ev_elite", evolve.elitism, 1, max_elite)

                prop_row("Workers", "Parallel evaluator worker threads/processes.")
                _, evolve.workers = imgui.slider_int("##ev_wrk", evolve.workers, 1, 16)

                prop_row("Latency Pen.", "Fitness penalty per millisecond of pipeline latency.")
                _, evolve.latency_weight = imgui.slider_float(
                    "##ev_latw", evolve.latency_weight, 0.0, 0.10, "%.4f"
                )

                prop_row("Complex. Pen.", "Fitness penalty per active CGP node (bloat control).")
                _, evolve.complexity_weight = imgui.slider_float(
                    "##ev_cmpw", evolve.complexity_weight, 0.0, 0.05, "%.4f"
                )

            imgui.spacing()
            _, evolve.seed_from_active = imgui.checkbox(
                "Seed from Active Vision Graph##ev_seed", evolve.seed_from_active
            )


def _draw_evolution_curves_plot(snap: dict[str, Any], height: float) -> None:
    pal = get_palette()
    best_c: list[float] = snap["best_curve"]
    mean_c: list[float] = snap["mean_curve"]
    hold_c: list[float] = snap["holdout_curve"]

    with bold_font():
        imgui.text_colored(pal.text, f"{fa6.ICON_FA_CHART_LINE}  Evolution Curves")
    imgui.same_line(spacing=14.0)
    imgui.text_colored(pal.ok, f"Best: {best_c[-1]:.3f}" if best_c else "Best: -")
    imgui.same_line(spacing=10.0)
    imgui.text_colored(pal.info, f"Mean: {mean_c[-1]:.3f}" if mean_c else "Mean: -")
    imgui.same_line(spacing=10.0)
    imgui.text_colored(pal.warn, f"Holdout: {hold_c[-1]:.3f}" if hold_c else "Holdout: -")

    if implot.begin_plot("##evolve_curves_plot", (-1.0, height), implot.Flags_.no_title):
        implot.setup_axes("Generation", "F1 Score", implot.AxisFlags_.auto_fit, implot.AxisFlags_.none)
        implot.setup_axis_limits(implot.ImAxis_.y1, 0.0, 1.05, implot.Cond_.always)
        if best_c:
            xs = np.arange(1, len(best_c) + 1, dtype=np.float64)
            ys = np.asarray(best_c, dtype=np.float64)
            implot.plot_line("Best F1", xs, ys, implot.Spec(line_color=pal.ok, line_weight=2.4))
        if mean_c:
            xs = np.arange(1, len(mean_c) + 1, dtype=np.float64)
            ys = np.asarray(mean_c, dtype=np.float64)
            implot.plot_line("Mean F1", xs, ys, implot.Spec(line_color=pal.info, line_weight=1.8))
        if hold_c:
            xs = np.arange(1, len(hold_c) + 1, dtype=np.float64)
            ys = np.asarray(hold_c, dtype=np.float64)
            implot.plot_line("Holdout F1", xs, ys, implot.Spec(line_color=pal.warn, line_weight=2.0))
        implot.end_plot()


def _draw_pareto_plot(evolve: EvolveUIState, snap: dict[str, Any], height: float) -> None:
    pal = get_palette()
    pareto: list[Any] = snap["pareto"]
    pop: list[Any] = snap["population"]
    champ = snap["champion"]

    with bold_font():
        imgui.text_colored(pal.text, f"{fa6.ICON_FA_GAUGE_HIGH}  Pareto Front (F1 vs Latency ms)")
    imgui.same_line(spacing=10.0)
    imgui.text_colored(pal.text_muted, f"({len(pareto)} Pareto pts)")

    if implot.begin_plot("##evolve_pareto_plot", (-1.0, height), implot.Flags_.no_title):
        implot.setup_axes("Latency (ms)", "F1 Score", implot.AxisFlags_.auto_fit, implot.AxisFlags_.none)
        implot.setup_axis_limits(implot.ImAxis_.y1, 0.0, 1.05, implot.Cond_.always)

        # Population scatter (background context)
        if pop:
            px = np.asarray([_safe_float(_get_field(r, "latency_ms", "avg_latency_ms", default=0.0)) for r in pop], dtype=np.float64)
            py = np.asarray([_safe_float(_get_field(r, "f1", "train_f1", "fitness", default=0.0)) for r in pop], dtype=np.float64)
            muted = (pal.text_muted[0], pal.text_muted[1], pal.text_muted[2], 0.45)
            implot.plot_scatter(
                "Population",
                px,
                py,
                implot.Spec(
                    marker=implot.Marker_.circle,
                    marker_size=4.0,
                    marker_fill_color=muted,
                    marker_line_color=muted,
                ),
            )

        # Pareto front line + scatter
        if pareto:
            indexed = [
                (
                    i,
                    _safe_float(_get_field(r, "avg_ms", "latency_ms", "avg_latency_ms", default=0.0)),
                    _safe_float(_get_field(r, "train_f1", "f1", "fitness", default=0.0)),
                )
                for i, r in enumerate(pareto)
            ]
            indexed_sorted = sorted(indexed, key=lambda t: t[1])
            fx = np.asarray([t[1] for t in indexed_sorted], dtype=np.float64)
            fy = np.asarray([t[2] for t in indexed_sorted], dtype=np.float64)
            implot.plot_line("Front", fx, fy, implot.Spec(line_color=pal.teal, line_weight=1.6))
            implot.plot_scatter(
                "Pareto",
                fx,
                fy,
                implot.Spec(
                    marker=implot.Marker_.diamond,
                    marker_size=6.5,
                    marker_fill_color=pal.teal,
                    marker_line_color=pal.text,
                ),
            )

            # Click to pick a Pareto candidate
            if implot.is_plot_hovered() and imgui.is_mouse_clicked(0):
                mp = implot.get_plot_mouse_pos()
                best_i = -1
                best_d2 = float("inf")
                x_span = max(1.0, float(np.max(fx) - np.min(fx)) if len(fx) > 1 else 10.0)
                for orig_idx, lx, ly in indexed:
                    dx = (lx - mp.x) / x_span
                    dy = ly - mp.y
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best_i = orig_idx
                if best_i >= 0 and best_d2 < 0.04:
                    evolve.selected_pareto_idx = best_i

            # Highlight selected Pareto point
            if 0 <= evolve.selected_pareto_idx < len(pareto):
                sr = pareto[evolve.selected_pareto_idx]
                sx = np.asarray([_safe_float(_get_field(sr, "avg_ms", "latency_ms", "avg_latency_ms", default=0.0))], dtype=np.float64)
                sy = np.asarray([_safe_float(_get_field(sr, "train_f1", "f1", "fitness", default=0.0))], dtype=np.float64)
                implot.plot_scatter(
                    "Selected",
                    sx,
                    sy,
                    implot.Spec(
                        marker=implot.Marker_.square,
                        marker_size=8.5,
                        marker_fill_color=pal.warn,
                        marker_line_color=pal.text,
                    ),
                )

        # Highlight Champion
        if champ is not None:
            cx = np.asarray([_safe_float(_get_field(champ, "latency_ms", "avg_latency_ms", default=0.0))], dtype=np.float64)
            cy = np.asarray([_safe_float(_get_field(champ, "f1", "train_f1", "fitness", default=0.0))], dtype=np.float64)
            implot.plot_scatter(
                "Champion",
                cx,
                cy,
                implot.Spec(
                    marker=implot.Marker_.asterisk,
                    marker_size=9.0,
                    marker_fill_color=pal.ok,
                    marker_line_color=pal.ok,
                ),
            )

        implot.end_plot()


def _draw_active_node_chain(active_ops: list[str]) -> None:
    pal = get_palette()
    imgui.text_colored(pal.text_muted, "Active Node Chain:")
    if not active_ops:
        imgui.same_line(spacing=8.0)
        badge("No champion evolved yet", tone="neutral")
        return

    imgui.spacing()
    avail_x = imgui.get_content_region_avail().x
    row_x = 0.0
    arrow_w = imgui.calc_text_size(fa6.ICON_FA_ARROW_RIGHT).x + 12.0

    for idx, op in enumerate(active_ops):
        pill_w = imgui.calc_text_size(op).x + 20.0
        needed = pill_w + (arrow_w if idx > 0 else 0.0)
        if idx > 0:
            if row_x + needed <= avail_x:
                imgui.same_line(spacing=6.0)
                imgui.align_text_to_frame_padding()
                imgui.text_colored(pal.text_muted, fa6.ICON_FA_ARROW_RIGHT)
                imgui.same_line(spacing=6.0)
                row_x += arrow_w
            else:
                row_x = 0.0
        badge(op, tone=_op_tone(op))
        row_x += pill_w + 6.0


def _draw_champion_and_preview_card(evolve: EvolveUIState, snap: dict[str, Any]) -> None:
    pal = get_palette()
    pareto: list[Any] = snap["pareto"]
    champ = snap["champion"]
    if 0 <= evolve.selected_pareto_idx < len(pareto):
        inspected = pareto[evolve.selected_pareto_idx]
        inspected_label = f"Pareto #{evolve.selected_pareto_idx + 1}"
    else:
        inspected = champ
        inspected_label = "Champion"

    active_ops = _extract_active_ops(inspected)

    with section_card(
        f"{inspected_label} Pipeline & Live Preview",
        fa6.ICON_FA_TROPHY,
        id_suffix="ev_champ",
    ) as opened:
        if not opened:
            return

        # 1. Active Node Chain Pills
        _draw_active_node_chain(active_ops)

        imgui.spacing()
        imgui.separator()
        imgui.spacing()

        # 2. Champion Actions Bar
        has_champ = inspected is not None
        imgui.begin_disabled(not has_champ)
        if primary_button("Load into Vision Graph", fa6.ICON_FA_DIAGRAM_PROJECT, width=190.0, height=28.0, tone="accent"):
            evolve.request_load_champion = True
        imgui.same_line(spacing=8.0)
        if toggle_pill("Export C++ (CM5)", False, icon=fa6.ICON_FA_CODE, tone="teal", height=28.0):
            evolve.request_export_cpp = True
        imgui.same_line(spacing=8.0)
        if toggle_pill("Save Preset JSON", False, icon=fa6.ICON_FA_FLOPPY_DISK, tone="info", height=28.0):
            evolve.request_save_json = True
        imgui.end_disabled()

        # Prev / Next Sample controls on the same row
        n_samp = len(evolve.samples)
        imgui.same_line(spacing=18.0)
        imgui.begin_disabled(n_samp == 0)
        if toggle_pill("Prev", False, icon=fa6.ICON_FA_CHEVRON_LEFT, height=28.0):
            if n_samp > 0:
                evolve.preview_sample_idx = (evolve.preview_sample_idx - 1) % n_samp
        imgui.same_line(spacing=4.0)
        if toggle_pill("Next", False, icon=fa6.ICON_FA_CHEVRON_RIGHT, height=28.0):
            if n_samp > 0:
                evolve.preview_sample_idx = (evolve.preview_sample_idx + 1) % n_samp
        imgui.end_disabled()

        imgui.same_line(spacing=8.0)
        imgui.align_text_to_frame_padding()
        with mono_font():
            if n_samp > 0:
                idx_clamped = evolve.preview_sample_idx % n_samp
                imgui.text_colored(pal.text_muted, f"Sample {idx_clamped + 1}/{n_samp}")
            else:
                imgui.text_colored(pal.text_muted, "No samples")

        if 0 <= evolve.selected_pareto_idx < len(pareto):
            imgui.same_line(spacing=12.0)
            if imgui.small_button("Reset to Champion##ev_rst_par"):
                evolve.selected_pareto_idx = -1

        imgui.spacing()

        # 3. Live Preview Image + Info Panel
        rem = imgui.get_content_region_avail()
        preview_h = max(140.0, min(260.0, rem.y if rem.y > 140.0 else 190.0))
        img_col_w = max(220.0, min(360.0, rem.x * 0.44))

        if imgui.begin_table("##ev_preview_tbl", 2, imgui.TableFlags_.sizing_stretch_prop | imgui.TableFlags_.no_pad_outer_x):
            imgui.table_setup_column("Preview", imgui.TableColumnFlags_.width_fixed, img_col_w)
            imgui.table_setup_column("Details", imgui.TableColumnFlags_.width_stretch, 1.0)
            imgui.table_next_row()

            # Left: Aspect-fitted preview texture
            imgui.table_set_column_index(0)
            if evolve.preview_tex_glo > 0:
                # Aspect-fit 4:3 inside (img_col_w - 8, preview_h)
                box_w = max(120.0, img_col_w - 10.0)
                box_h = preview_h
                aspect = 4.0 / 3.0
                if box_w / max(1.0, box_h) > aspect:
                    draw_h = box_h
                    draw_w = draw_h * aspect
                else:
                    draw_w = box_w
                    draw_h = draw_w / aspect
                imgui.image(imgui.ImTextureRef(evolve.preview_tex_glo), (draw_w, draw_h))
            else:
                imgui.push_style_color(imgui.Col_.child_bg, pal.input_bg)
                imgui.push_style_color(imgui.Col_.border, pal.border_subtle)
                if imgui.begin_child("##ev_no_preview", (max(120.0, img_col_w - 10.0), preview_h), imgui.ChildFlags_.borders):
                    imgui.spacing()
                    imgui.text_colored(pal.text_muted, f"  {fa6.ICON_FA_EYE}  Live preview appears once")
                    imgui.text_colored(pal.text_muted, "      benchmark & champion are ready.")
                imgui.end_child()
                imgui.pop_style_color(2)

            # Right: GT vs Predicted info & Champion metrics
            imgui.table_set_column_index(1)
            with bold_font():
                imgui.text_colored(pal.text, f"{fa6.ICON_FA_MICROCHIP}  Evaluation Diagnostics")
            imgui.spacing()

            if evolve.preview_info:
                info_low = evolve.preview_info.lower()
                if any(k in info_low for k in ("match", "hit", "tp", "pass", "ok")):
                    badge("Detection Match", tone="ok", icon=fa6.ICON_FA_CHECK)
                elif any(k in info_low for k in ("miss", "fn", "fp", "fail")):
                    badge("Detection Mismatch", tone="warn", icon=fa6.ICON_FA_TRIANGLE_EXCLAMATION)
                else:
                    badge("Sample Telemetry", tone="info", icon=fa6.ICON_FA_EYE)
                imgui.spacing()
                with mono_font():
                    imgui.text_wrapped(evolve.preview_info)
            else:
                imgui.text_colored(pal.text_muted, "No sample prediction rendered yet.")

            if inspected is not None:
                imgui.spacing()
                imgui.separator()
                imgui.spacing()
                c_f1 = _safe_float(_get_field(inspected, "f1", "train_f1", "fitness", default=0.0))
                c_hf1 = _safe_float(_get_field(inspected, "holdout_f1", "val_f1", default=0.0))
                c_lat = _safe_float(_get_field(inspected, "latency_ms", "avg_latency_ms", default=0.0))
                with mono_font():
                    imgui.text_colored(pal.ok, f"Train F1   : {c_f1:.4f}")
                    imgui.text_colored(pal.teal, f"Holdout F1 : {c_hf1:.4f}")
                    imgui.text_colored(pal.info, f"Latency    : {c_lat:.2f} ms")
                    imgui.text_colored(pal.text_muted, f"Active Ops : {len(active_ops)}")

            imgui.end_table()


def draw_evolve_workspace(
    win_w: int,
    top_h: float,
    body_h: float,
    ui_state: Any,
    root_dir: Path,
    left_x: float = 0.0,
) -> None:
    """Render the full-body Genetic Vision Evolver (CGP) dashboard workspace."""
    del root_dir  # Reserved for future preset browsing/exports
    evolve = _resolve_evolve_state(ui_state)
    snap = _extract_session_snapshot(evolve.session, evolve.generations)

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

    if imgui.begin("##WorkspaceGeneticEvolver", None, wflags):
        avail = imgui.get_content_region_avail()
        left_w = 320.0

        # Left Column (320px)
        if imgui.begin_child("##EvolveLeftCol", (left_w, avail.y), imgui.ChildFlags_.none):
            _draw_left_column(evolve, snap, ui_state)
        imgui.end_child()

        imgui.same_line(spacing=10.0)

        # Right Main Dashboard
        if imgui.begin_child("##EvolveRightDash", (0.0, avail.y), imgui.ChildFlags_.none):
            # 1. Top KPI Stat Row
            gen = snap["generation"]
            tot = snap["total_generations"]
            best_f1 = snap["best_f1"]
            hold_f1 = snap["holdout_f1"]
            lat_ms = snap["latency_ms"]
            act_n = snap["active_nodes"]
            eps = snap["evals_per_s"]

            f1_tone = "ok" if best_f1 >= 0.70 else ("warn" if best_f1 > 0.0 else "neutral")
            lat_tone = "neutral" if lat_ms <= 0.0 else ("ok" if lat_ms <= 5.0 else ("warn" if lat_ms <= 12.0 else "err"))

            stat_row([
                ("Generation", f"{gen} / {tot}", "accent" if snap["running"] else "neutral"),
                ("Best F1", f"{best_f1:.3f}", f1_tone),
                ("Holdout F1", f"{hold_f1:.3f}", "teal" if hold_f1 > 0.0 else "neutral"),
                ("Latency (ms)", f"{lat_ms:.2f}", lat_tone),
                ("Active Nodes", f"{act_n}", "info" if act_n > 0 else "neutral"),
                ("Evals / s", f"{eps:.1f}", "neutral"),
            ])

            # 2. Middle Dual ImPlot Row (50/50)
            right_avail = imgui.get_content_region_avail()
            plot_h = max(165.0, min(260.0, right_avail.y * 0.36))
            if imgui.begin_table("##EvolveDualPlots", 2, imgui.TableFlags_.sizing_stretch_same):
                imgui.table_next_column()
                with section_card("Evolution Telemetry", id_suffix="ev_plot_l") as ok_l:
                    if ok_l:
                        _draw_evolution_curves_plot(snap, plot_h)

                imgui.table_next_column()
                with section_card("Latency-Accuracy Trade-off", id_suffix="ev_plot_r") as ok_r:
                    if ok_r:
                        _draw_pareto_plot(evolve, snap, plot_h)

                imgui.end_table()

            # 3. Bottom Champion & Live Preview Card
            _draw_champion_and_preview_card(evolve, snap)

        imgui.end_child()

    imgui.end()


__all__ = [
    "BENCHMARK_MODES",
    "TARGET_MODES",
    "EvolveUIState",
    "draw_evolve_workspace",
]
