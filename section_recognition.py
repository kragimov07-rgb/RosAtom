"""Выбор каталога и интерпретация обнаруженных профилей для CLI и окна программы."""

from section_calibration import apply_profile_calibration
from section_geology import interpret_fallback_profile, interpret_profile
from section_groundwater_profile import refresh_profile_water
from section_legend_catalog import select_fallback_legend
from section_legend_model import SOURCES


def selection_note(selection):
    hatches = "по штриховкам и цвету фона" if (selection.get("color_evidence") or {}).get("used") else "по штриховкам"
    source = {
        "printed_legend_reference": "по ссылке на легенду в чертеже",
        "hatches": hatches,
        "default": "резервный каталог, мало различимых знаков",
    }.get(selection.get("basis"), "по общему каталогу")
    confidence = {"low": "низкая", "medium": "средняя", "high": "высокая"}.get(selection.get("confidence"))
    note = f"Приложение {selection['legend'].removeprefix('appendix')} · {source}"
    return f"{note} · уверенность {confidence}" if confidence else note


def complete_profiles(image, profiles, engine, legend, rock_method="auto", *, selection=None):
    """None запрашивает подбор по всему листу, 'none' явно отключает интерпретацию."""
    if legend is None:
        selection = selection or select_fallback_legend(image, profiles, engine)
        legend = selection["legend"]
    for profile in profiles:
        wells = profile["wells"]
        bounds = profile["bounds_px"]
        scale = profile.get("vertical_m_per_px")
        apply_profile_calibration(wells, image, engine, bounds, read_horizons=legend in SOURCES)
        refresh_profile_water(image, wells, bounds, None if legend == "none" else legend, engine)
        if selection:
            interpret_fallback_profile(image, wells, engine, bounds, selection, scale, rock_method)
        elif legend != "none":
            interpret_profile(image, wells, engine, bounds, legend, scale, rock_method)
    return legend, selection


def needs_catalog_recovery(project):
    """Старый автоматический проект, где распознавание остановилось после поиска стволов."""
    return (not project.get("legend") and project.get("legend_mode") != "none"
            and any("contact_candidates_px" in w for p in project.get("profiles", ()) for w in p["wells"]))


def recover_catalog_project(project, image, engine):
    profiles = project["profiles"]
    selection = select_fallback_legend(image, profiles, engine)
    method = project.get("rock_method") or "auto"
    for profile in profiles:
        interpret_fallback_profile(image, profile["wells"], engine, profile.get("bounds_px"), selection,
                                   profile.get("vertical_m_per_px"), method)
    project.update(legend=selection["legend"], legend_selection=selection, rock_method=method)
    return selection
