"""Post-render overlay compositing (halos, annotations, legend, colorbar, background, DPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from atmos_studio.render.resolve import ResolvedScene


def postprocess_rendered_png(out_png: Path, resolved: ResolvedScene) -> None:
    """Apply optical halos, 2D overlays, background compositing, and DPI metadata using *resolved*."""
    if not out_png.is_file() or resolved.raw_rgba:
        return

    payload = resolved.payload
    style_dict = resolved.style
    eff_bg = str(
        resolved.background
        or (style_dict.get("render", {}) or {}).get("background", "transparent")
        or "transparent"
    ).strip()
    target_dpi = max(72, int(resolved.dpi)) if resolved.dpi is not None else None

    raw_lights: list[Any] = []
    if isinstance(payload.get("light_sources"), list):
        raw_lights.extend(payload["light_sources"])
    if isinstance(style_dict, dict) and isinstance(style_dict.get("light_sources"), list):
        raw_lights.extend(style_dict["light_sources"])
    has_halos = any(isinstance(lc, dict) and float(lc.get("halo", 0.0)) > 0.01 for lc in raw_lights)

    dimers_ov = style_dict.get("dimers") if isinstance(style_dict, dict) else None
    has_annotations = (
        bool(payload.get("annotations"))
        or (isinstance(style_dict, dict) and bool(style_dict.get("annotations")))
        or (isinstance(dimers_ov, dict) and bool(dimers_ov.get("enabled")) and bool(dimers_ov.get("show_distance")))
    )
    ov_cfg = style_dict.get("overlays", {}) if isinstance(style_dict, dict) else {}
    has_legend = bool(resolved.legend) or (isinstance(ov_cfg, dict) and bool(ov_cfg.get("legend", False)))

    cb_colors = payload.get("color_by_colors")
    colorbar: tuple[str, float, float, str] | None = None
    if isinstance(cb_colors, list) and any(c for c in cb_colors):
        from atmos_studio.viewport3d import colormap_info_from_meta

        colorbar = colormap_info_from_meta(payload.get("color_by"))

    project_overlays = resolved.project_overlays or {}
    want_scale_bar = bool(project_overlays.get("scale_bar"))
    want_axes = bool(project_overlays.get("axes"))
    want_labels = bool(project_overlays.get("labels"))
    has_scene_overlays = (
        has_halos
        or has_annotations
        or has_legend
        or colorbar is not None
        or want_scale_bar
        or want_axes
        or want_labels
    )

    if not has_scene_overlays and eff_bg.lower() == "transparent":
        if target_dpi is not None:
            from atmos_studio.core.config import embed_png_dpi

            embed_png_dpi(out_png, target_dpi)
        return

    from PIL import Image
    from atmos_studio.core.config import composite_rgba_background

    with Image.open(out_png) as im_in:
        dpi_meta = im_in.info.get("dpi")
        img = im_in.convert("RGBA")

    if has_scene_overlays:
        from atmos_studio.viewport3d import (
            ViewportScene,
            preset_to_quat,
            render_annotations_overlay,
            render_atom_labels_and_selection_overlay,
            render_colorbar_overlay,
            render_emitter_glow_underlay,
            render_legend_overlay,
            render_reference_axes_overlay,
            render_scale_bar_overlay,
        )

        vp = ViewportScene.from_neutral_dict(
            payload,
            style=style_dict,
            radius_scale=float(resolved.radius_scale),
            bonds_mode="none",
            bond_color=resolved.bond_color,
            show_cell=not bool(resolved.no_cell),
        )
        res_x, res_y = img.size
        aspect = res_x / max(1, res_y)
        if isinstance(resolved.view, dict):
            vp.apply_view_dict(resolved.view, aspect=aspect, crop_z=resolved.crop_z, fit_override=resolved.fit_view)
        else:
            q = preset_to_quat(str(resolved.view), vp.cell_vecs if vp.has_cell else None)
            vp.fit_camera(quat=q, aspect=aspect, crop_z=resolved.crop_z)

        overlay_dark = (
            eff_bg.lower() == "dark"
            if eff_bg.lower() in ("dark", "white") or "dark_backdrop" not in project_overlays
            else bool(project_overlays["dark_backdrop"])
        )
        if has_halos:
            img = render_emitter_glow_underlay(img, vp, res_x, res_y)
        if want_scale_bar:
            render_scale_bar_overlay(
                img,
                vp.ortho_scale,
                res_x,
                res_y,
                dark_backdrop=overlay_dark,
                vp=vp,
                transparent_bg=(eff_bg.lower() == "transparent"),
            )
        if want_axes:
            render_reference_axes_overlay(
                img,
                vp.quat,
                axes_pos=tuple(vp.axes_pos),
                show_labels=True,
                dark_backdrop=overlay_dark,
                cell_vecs=vp.cell_vecs if vp.has_cell else None,
                show_disc=False,
            )
        if want_labels:
            render_atom_labels_and_selection_overlay(img, vp, res_x, res_y, draw_labels=True, draw_selection=False)
        if has_annotations:
            render_annotations_overlay(img, vp, res_x, res_y, dark_backdrop=overlay_dark)
        if has_legend:
            render_legend_overlay(img, vp, res_x, res_y, dark_backdrop=overlay_dark)
        if colorbar is not None:
            render_colorbar_overlay(
                img,
                str(colorbar[0]),
                float(colorbar[1]),
                float(colorbar[2]),
                title=str(colorbar[3]) if len(colorbar) >= 4 and colorbar[3] else "Z (Å)",
                dark_backdrop=overlay_dark,
                colorbar_pos=project_overlays.get("colorbar_pos"),
            )

    if eff_bg.lower() != "transparent":
        img = composite_rgba_background(img, eff_bg)

    save_kwargs: dict[str, Any] = {"format": "PNG"}
    if target_dpi is not None:
        save_kwargs["dpi"] = (target_dpi, target_dpi)
    elif dpi_meta is not None:
        save_kwargs["dpi"] = dpi_meta
    img.save(out_png, **save_kwargs)
