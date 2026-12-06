"""Поддерживать привязку уровня воды к исходному профилю и его текущей разметке."""

import hashlib
import json

from section_groundwater import find_groundwater_intersections
from section_water_level import resolve_water_level


def _geometry(well):
    return [*well.get("mouth_px", ()), *well.get("bottom_px", ())]


def _profile_axes(wells):
    axes = sorted(_geometry(w) for w in wells if len(_geometry(w)) == 4)
    return hashlib.sha256(json.dumps(axes, separators=(",", ":")).encode("ascii")).hexdigest()


def needs_profile_water(wells, bounds=None, legend=None):
    axes = _profile_axes(wells)
    bounds = list(bounds) if bounds is not None else None
    for well in wells:
        old = well.get("groundwater") or {}
        geometry = _geometry(well)
        if old.get("status") == "manual" or len(geometry) != 4 or geometry[3] <= geometry[1]:
            continue
        if (old.get("profile_axes") != axes or old.get("geometry_px") != geometry
                or old.get("kind") == "marker" and old.get("well_depth_m") != well.get("depth_m")
                or old.get("legend") != legend or old.get("bounds_px") != bounds
                or old.get("status") not in ("detected", "not_found", "ambiguous")):
            return True
    return False


def refresh_profile_water(image, wells, bounds=None, legend=None, engine=None):
    """Искать связанные графические знаки на полном профиле, сохраняя ручные измерения."""
    valid = [w for w in wells if len(_geometry(w)) == 4 and w["bottom_px"][1] > w["mouth_px"][1]]
    if not needs_profile_water(wells, bounds, legend):
        return False
    axes = _profile_axes(wells)
    bounds = list(bounds) if bounds is not None else None
    hits = find_groundwater_intersections(image, valid, bounds, legend=legend)
    for well, hit in zip(valid, hits, strict=True):
        if (well.get("groundwater") or {}).get("status") == "manual":
            continue
        if hit is None:
            observation = {"status": "not_found"}
        else:
            observation = {"status": "detected", **hit}
        observation.update(geometry_px=_geometry(well), profile_axes=axes, legend=legend, bounds_px=bounds)
        if observation.get("kind") == "marker" and observation.get("point_px"):
            observation["well_depth_m"] = well.get("depth_m")
            from axcore.water_label import read_marker_depth
            if engine is None:
                from rapidocr_onnxruntime import RapidOCR
                engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
            reading = read_marker_depth(image, well, observation, engine)
            if reading is not None:
                observation["label"] = reading
        well["groundwater"] = observation
    return True


def record_water_elevations(project):
    """Сохранить текущие абсолютные отметки для потребителей JSON, включая null без данных."""
    for profile in project.get("profiles", []):
        scale = profile.get("vertical_m_per_px")
        for well in profile["wells"]:
            level = resolve_water_level(well, scale)
            well.update(water_elevation_m=level.elevation_m, water_elevation_source=level.source,
                        water_elevation_status=level.status)


def upgrade_project_water(project, image):
    changed = False
    for profile in project["profiles"]:
        changed |= refresh_profile_water(image, profile["wells"], profile.get("bounds_px"), project.get("legend"))
    record_water_elevations(project)
    return changed
