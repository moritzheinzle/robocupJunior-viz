"""``MazeData`` <-> :class:`MazeDoc` (the editable maze document) and ``GeneratorParams`` -> ``GeneratorConfig``.

The mapping is lossless for everything ``MazeData`` stores, up to float noise below 1e-9 m from the mm
conversion. Stairs are not modelled by the loader (they load as ramps), so the document has none either.
"""

from __future__ import annotations

from ..core.maze_generator import GeneratorConfig
from ..core.maze_rules import Issue
from ..core.maze_schema import (
    MazeData,
    MazeSettings,
    ObstacleSpec,
    SmileyStyle,
    SpawnSpec,
    SpeedBumpSpec,
    TileSpec,
    VictimSpec,
)
from .schemas.maze import (
    GeneratorParams,
    IssueDto,
    LevelDoc,
    MazeDoc,
    MazeSettingsDoc,
    ObstacleDoc,
    RampDoc,
    SmileyStyleDoc,
    SpeedBumpDoc,
    StartDoc,
    TileDoc,
    VictimDoc,
    WallPosDoc,
    WallsDoc,
)

_LONG = {"N": "north", "E": "east", "S": "south", "W": "west"}
_SHORT = {v: k for k, v in _LONG.items()}
_SURF_TO_DOC = {"white": "standard"}
_SURF_FROM_DOC = {"standard": "white"}
_DEFAULT_RINGS = ["#d32f2f", "#fbc02d", "#388e3c", "#1976d2", "#212121"]


def _mm(m: float) -> float:
    return round(m * 1000.0, 6)


def maze_to_doc(maze: MazeData) -> MazeDoc:
    st = maze.settings
    s_m, h_m = st.tile_size_m, st.wall_height_m
    level_elev: dict[int, float] = {}
    for t in maze.tiles.values():
        if t.floor != "ramp":
            level_elev.setdefault(t.elevation_level, t.elevation_m)
    for t in maze.tiles.values():
        level_elev.setdefault(t.elevation_level, t.elevation_m)
    tiles: list[TileDoc] = []
    for (_, _, layer), t in sorted(maze.tiles.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
        is_ramp = t.floor == "ramp"
        same = abs(t.elevation_m - level_elev[t.elevation_level]) < 1e-9
        tiles.append(
            TileDoc(
                level=t.elevation_level,
                col=t.col,
                row=t.row,
                surface=_SURF_TO_DOC.get(t.floor, t.floor),  # type: ignore[arg-type]
                walls=WallsDoc(**{_SHORT[s]: bool(v) for s, v in t.walls.items()}),
                hazard_zone=t.hazard_zone,
                debris=t.debris,
                elevation_mm=None if same and not is_ramp else _mm(t.elevation_m),
                speed_bump=(
                    SpeedBumpDoc(height_mm=_mm(t.speed_bump.height_m), orientation=t.speed_bump.orientation)  # type: ignore[arg-type]
                    if t.speed_bump
                    else None
                ),
                obstacles=[
                    ObstacleDoc(
                        shape=o.shape,  # type: ignore[arg-type]
                        x=o.pos_xy[0], y=o.pos_xy[1],
                        radius_mm=_mm(o.radius_m), width_mm=_mm(o.width_m), depth_mm=_mm(o.depth_m),
                        height_mm=_mm(o.height_m),
                    )
                    for o in t.obstacles
                ],
                ramp=(
                    RampDoc(direction=_SHORT[t.ramp_direction], end_elevation_mm=_mm(t.ramp_end_elevation_m))  # type: ignore[arg-type]
                    if is_ramp and t.ramp_direction
                    else None
                ),
                layer=layer if layer != t.elevation_level else None,
            )
        )
    victims = [
        VictimDoc(
            id=v.id,
            level=v.elevation_level,
            col=v.col,
            row=v.row,
            side=_SHORT[v.wall_side],  # type: ignore[arg-type]
            category=v.type,
            subtype=v.subtype,
            wall_pos=WallPosDoc(
                x=0.5 + v.offset_xy[0] / s_m,
                y=(v.mount_y_m / h_m) if v.mount_y_m is not None else None,
            ),
            offset_y_mm=_mm(v.offset_xy[1]),
            rotation_deg=v.rotation_deg,
            scale=v.scale,
            diameter_mm=_mm(v.diameter_m),
            protrusion_mm=_mm(v.protrusion_m),
            style=SmileyStyleDoc(
                stroke_color=v.style.stroke_color, stroke_width=v.style.stroke_width,
                bg_color=v.style.bg_color, eye_shape=v.style.eye_shape,
            ),
            rings=list(v.rings),
        )
        for v in maze.victims
    ]
    return MazeDoc(
        name=maze.name,
        settings=MazeSettingsDoc(
            tile_size_mm=_mm(s_m), wall_height_mm=_mm(h_m), wall_thickness_mm=_mm(st.wall_thickness_m),
            ceiling_clearance_mm=st.ceiling_clearance_mm, ramp_elevation_mm=_mm(st.ramp_elevation_m),
        ),
        cols=maze.cols,
        rows=maze.rows,
        start=StartDoc(col=maze.spawn.col, row=maze.spawn.row, heading_deg=maze.spawn.heading_deg),
        levels=[LevelDoc(level=lv, elevation_mm=_mm(e)) for lv, e in sorted(level_elev.items())],
        tiles=tiles,
        victims=victims,
    )


def doc_to_maze(doc: MazeDoc) -> MazeData:
    sd = doc.settings
    s_m, h_m = sd.tile_size_mm / 1000.0, sd.wall_height_mm / 1000.0
    settings = MazeSettings(
        tile_size_m=s_m, wall_height_m=h_m, wall_thickness_m=sd.wall_thickness_mm / 1000.0,
        ramp_elevation_m=sd.ramp_elevation_mm / 1000.0, ceiling_clearance_mm=sd.ceiling_clearance_mm,
    )
    level_elev = {lv.level: lv.elevation_mm / 1000.0 for lv in doc.levels}
    tiles: dict[tuple[int, int, int], TileSpec] = {}
    max_level = 0
    for td in sorted(doc.tiles, key=lambda t: t.surface == "ramp"):  # flat tiles first (stable)
        is_ramp = td.surface == "ramp"
        elev = td.elevation_mm / 1000.0 if td.elevation_mm is not None else level_elev.get(td.level, 0.0)
        end = td.ramp.end_elevation_mm / 1000.0 if td.ramp else elev
        layer = td.layer if td.layer is not None else td.level
        if td.layer is None and is_ramp and (td.col, td.row, layer) in tiles:
            layer = 100 + td.level  # a ramp overlays the ground tile below it (2027 convention)
        tiles[(td.col, td.row, layer)] = TileSpec(
            col=td.col,
            row=td.row,
            floor=_SURF_FROM_DOC.get(td.surface, td.surface),  # type: ignore[arg-type]
            elevation_level=td.level,
            elevation_m=elev,
            ramp_end_elevation_m=end,
            ramp_direction=_LONG[td.ramp.direction] if td.ramp else None,  # type: ignore[arg-type]
            hazard_zone=td.hazard_zone,
            debris=td.debris,
            speed_bump=(
                SpeedBumpSpec(height_m=td.speed_bump.height_mm / 1000.0, orientation=td.speed_bump.orientation)
                if td.speed_bump
                else None
            ),
            obstacles=[
                ObstacleSpec(
                    shape=o.shape, pos_xy=(o.x, o.y), radius_m=o.radius_mm / 1000.0,
                    width_m=o.width_mm / 1000.0, depth_m=o.depth_mm / 1000.0, height_m=o.height_mm / 1000.0,
                )
                for o in td.obstacles
            ],
            walls={_LONG[s]: bool(getattr(td.walls, s)) for s in "NESW"},  # type: ignore[misc]
        )
        if not is_ramp:
            max_level = max(max_level, td.level)
    victims = [
        VictimSpec(
            id=v.id,
            col=v.col,
            row=v.row,
            wall_side=_LONG[v.side],  # type: ignore[arg-type]
            type=v.category,
            subtype=v.subtype,
            elevation_level=v.level,
            offset_xy=((v.wall_pos.x - 0.5) * s_m, v.offset_y_mm / 1000.0),
            rotation_deg=v.rotation_deg,
            scale=v.scale,
            diameter_m=v.diameter_mm / 1000.0,
            mount_y_m=(v.wall_pos.y * h_m) if v.wall_pos.y is not None else None,
            protrusion_m=v.protrusion_mm / 1000.0,
            style=SmileyStyle(
                stroke_color=v.style.stroke_color, stroke_width=v.style.stroke_width,
                bg_color=v.style.bg_color, eye_shape=v.style.eye_shape,
            ),
            rings=list(v.rings) if v.rings else list(_DEFAULT_RINGS),
        )
        for v in doc.victims
    ]
    return MazeData(
        schema_version="2027.1.0",
        name=doc.name,
        settings=settings,
        cols=doc.cols,
        rows=doc.rows,
        tiles=tiles,
        victims=victims,
        spawn=SpawnSpec(col=doc.start.col, row=doc.start.row, heading_deg=doc.start.heading_deg),
        max_level=max_level,
    )


def issue_dto(i: Issue) -> IssueDto:
    return IssueDto(
        code=i.code, severity=i.severity, message=i.message, level=i.level, col=i.col, row=i.row, side=i.side  # type: ignore[arg-type]
    )


def generator_config(p: GeneratorParams) -> GeneratorConfig:
    return GeneratorConfig(**p.model_dump())
