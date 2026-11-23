"""Evolve section DTOs (chunk E3): backends, benchmark build/cache, the evolution config (with bounds for the web
inspector), the live ``EvolveDetail`` payload (topic ``job:<id>`` and ``GET /api/evolve/{job}``), candidate actions and
the ``evolve.preview:<job>`` frame meta."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..jobs import JobInfo
from .arena import _ui


class _Req(BaseModel):
    """Request bodies reject unknown keys, so a typo is a 422 instead of a silently ignored setting."""

    model_config = ConfigDict(extra="forbid")


# -- backends ---------------------------------------------------------------------------------------------------------


class EvolveBackendInfo(BaseModel):
    name: str
    display_name: str
    description: str


class EvolveBackendList(BaseModel):
    backends: list[EvolveBackendInfo]
    target_modes: list[str]
    benchmark_modes: list[str]


# -- benchmarks -------------------------------------------------------------------------------------------------------


class BenchmarkMode(StrEnum):
    synthetic = "synthetic"  # pure CPU/OpenCV, runs as a thread job
    pack3d = "pack3d"  # PBR fisheye renders of the loaded maze's victims and walls (GL-slice job)
    maze = "maze"  # one automatic drive through the loaded maze with cached stereo frames (GL-slice job)


class BenchmarkRequest(_Req):
    """``POST /api/evolve/benchmarks``. ``maze_sim_s`` only applies to ``maze``. The 3D modes use the live maze,
    lighting and lens: those are part of the cache key."""

    mode: BenchmarkMode = BenchmarkMode.synthetic
    num_samples: int = Field(24, ge=4, le=400, json_schema_extra=_ui(1))
    holdout_frac: float = Field(0.2, ge=0.05, le=0.5, json_schema_extra=_ui(0.05))
    seed: int = Field(42, ge=0, le=2**31 - 1)
    maze_sim_s: float = Field(25.0, ge=5.0, le=120.0, json_schema_extra=_ui(1.0, "s"))
    force: bool = False  # rebuild even when an identical benchmark is cached


class BenchmarkSampleInfo(BaseModel):
    index: int
    label: str
    bbox: list[int] | None = None
    holdout: bool = False
    meta: str = ""


class BenchmarkInfo(BaseModel):
    id: str
    state: Literal["building", "ready"]
    mode: BenchmarkMode
    config: BenchmarkRequest
    job_id: str | None = None
    n_samples: int = 0
    n_holdout: int = 0
    n_positive: int = 0
    labels: dict[str, int] = Field(default_factory=dict)
    width: int = 0
    height: int = 0
    bytes: int = 0
    created: float = 0.0
    samples: list[BenchmarkSampleInfo] = Field(default_factory=list)


class BenchmarkList(BaseModel):
    benchmarks: list[BenchmarkInfo]
    cache_bytes: int
    cache_max_bytes: int
    cache_max_entries: int


class BenchmarkBuild(BaseModel):
    """Answer of ``POST /api/evolve/benchmarks``: ``job`` is null when the benchmark was already cached (``cached``) or
    an identical build is already running (then ``job`` is that job)."""

    benchmark_id: str
    cached: bool
    job: JobInfo | None = None


# -- evolution --------------------------------------------------------------------------------------------------------


class EvolveConfigDto(_Req):
    """Bounds mirror what the backends and the legacy desktop UI panel accept; ``workers`` stays small because candidate evaluation
    shares the GIL with the engine and the web server."""

    backend: str = Field("cgp_nsga2", min_length=1, max_length=64)
    target_mode: Literal["roi_finder", "end_to_end"] = "roi_finder"
    population_size: int = Field(20, ge=4, le=200, json_schema_extra=_ui(1))
    max_generations: int = Field(40, ge=1, le=500, json_schema_extra=_ui(1))
    num_nodes: int = Field(12, ge=4, le=64, json_schema_extra=_ui(1))
    elite_count: int = Field(3, ge=1, le=32, json_schema_extra=_ui(1))
    mutation_rate: float = Field(0.22, ge=0.01, le=1.0, json_schema_extra=_ui(0.01))
    crossover_rate: float = Field(0.55, ge=0.0, le=1.0, json_schema_extra=_ui(0.01))
    latency_weight: float = Field(0.015, ge=0.0, le=1.0, json_schema_extra=_ui(0.001))
    complexity_weight: float = Field(0.008, ge=0.0, le=1.0, json_schema_extra=_ui(0.001))
    fp_penalty_weight: float = Field(0.08, ge=0.0, le=2.0, json_schema_extra=_ui(0.01))
    iou_threshold: float = Field(0.35, ge=0.05, le=0.95, json_schema_extra=_ui(0.01))
    workers: int = Field(2, ge=1, le=8, json_schema_extra=_ui(1))
    seed: int = Field(42, ge=0, le=2**31 - 1)
    classifier_op: str = Field("onnx_classifier", min_length=1, max_length=64)
    onnx_path: str = Field("models/smiley_32x32.onnx", min_length=1, max_length=256)  # under models/

    @model_validator(mode="after")
    def _check(self) -> EvolveConfigDto:
        if self.elite_count > self.population_size:
            raise ValueError("elite_count must not exceed population_size")
        return self


class EvolveStart(_Req):
    """``POST /api/evolve``. ``seed_tab`` seeds the backend with a copy of that tab's graph (read once, briefly)."""

    config: EvolveConfigDto = Field(default_factory=EvolveConfigDto)
    benchmark_id: str = Field(min_length=1, max_length=64)
    seed_tab: str | None = Field(None, max_length=32)
    name: str | None = Field(None, min_length=1, max_length=80)


class CandidateMetrics(BaseModel):
    fitness: float
    train_f1: float
    val_f1: float
    mean_iou: float
    precision: float
    recall: float
    avg_fp_per_frame: float
    avg_ms: float
    active_nodes: int
    error: str | None = None


class CandidateDto(BaseModel):
    id: int
    generation: int
    quality: float  # 0.65 * train_f1 + 0.35 * mean_iou (the first Pareto objective)
    ops: list[str]
    metrics: CandidateMetrics


class CandidateFull(CandidateDto):
    graph: dict  # the VisionGraph document


class GenerationDto(BaseModel):
    generation: int
    best_fitness: float
    mean_fitness: float
    best_f1: float
    mean_f1: float
    best_val_f1: float
    best_iou: float
    best_ms: float
    best_nodes: int
    mutation_rate: float
    pareto_size: int
    elapsed_s: float


EvolveState = Literal["starting", "running", "paused", "stopping", "finished", "stopped", "cancelled", "failed"]


class EvolveDetail(BaseModel):
    """Live state of one evolution. ``pareto`` is the non-dominated front (quality, latency, nodes), ``population`` the
    last evaluated generation (best 100 by fitness). After a cancel or stop mid-generation the already evaluated
    candidates of that generation are merged into ``champion``/``pareto`` (``partial``)."""

    job_id: str
    run_id: str | None = None
    state: EvolveState
    backend: str
    target_mode: str
    benchmark_id: str
    n_samples: int
    seed: int
    generation: int
    max_generations: int
    gen_size: int = 0
    gen_done: int = 0  # candidates of the running generation already evaluated
    evals_total: int = 0
    evals_per_sec: float = 0.0
    elapsed_s: float = 0.0
    status_text: str = ""
    error: str | None = None
    partial: bool = False
    history: list[GenerationDto] = Field(default_factory=list)
    champion: CandidateDto | None = None
    pareto: list[CandidateDto] = Field(default_factory=list)
    population: list[CandidateDto] = Field(default_factory=list)


class EvolveSessionSummary(BaseModel):
    job_id: str
    run_id: str | None = None
    state: EvolveState
    backend: str
    benchmark_id: str
    generation: int
    max_generations: int
    best_fitness: float | None = None
    stream_preview: str


class EvolveSessionList(BaseModel):
    sessions: list[EvolveSessionSummary]


class BurstBody(_Req):
    multiplier: float = Field(2.5, ge=1.0, le=10.0)
    generations: int = Field(3, ge=1, le=50)


# -- candidate actions ------------------------------------------------------------------------------------------------


class ToVisionBody(_Req):
    """Champion/candidate -> Vision tab. The default creates a **new** tab. ``replace`` overwrites ``target_tab`` and
    needs both ``target_tab`` and ``base_rev`` (the revision the client last saw; 409 when it moved on)."""

    mode: Literal["new_tab", "replace"] = "new_tab"
    name: str | None = Field(None, min_length=1, max_length=60)
    target_tab: str | None = Field(None, max_length=32)
    base_rev: int | None = Field(None, ge=0)


class SaveCandidateBody(_Req):
    """Write the candidate graph to ``assets/vision_pipelines/<name>.json``; an existing file needs ``overwrite``."""

    name: str = Field(min_length=1, max_length=80)
    overwrite: bool = False


# -- preview stream ---------------------------------------------------------------------------------------------------


class PreviewSelect(_Req):
    """Which candidate (``null`` = the current champion) is drawn on which benchmark sample."""

    cand: int | None = Field(None, ge=0)
    sample: int = Field(0, ge=0)


class PreviewState(BaseModel):
    stream: str
    cand: int | None = None
    sample: int = 0
    n_samples: int = 0


class EvolvePreviewMeta(BaseModel):
    """Per-frame meta of ``evolve.preview:<job>``: GT (green) and predicted ROIs (cyan) are already drawn into the
    frame; this is the diagnostic data around it."""

    job_id: str
    cand: int
    sample: int
    n_samples: int
    generation: int
    label: str
    holdout: bool
    gt_bbox: list[int] | None = None
    sample_meta: str = ""
    info: str = ""
    w: int
    h: int
