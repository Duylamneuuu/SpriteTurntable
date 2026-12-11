#!/usr/bin/env python3
"""SpriteTurntable pixelizer: Block Color Voting, OKLab Palette, 1px Outline, Normal Map & Aseprite Exporter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def hex_to_rgb(hex_str: str) -> np.ndarray:
    s = hex_str.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float32)


def rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(max(0, min(255, round(float(c))))) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def load_rgba_float01(png_path: Path) -> np.ndarray:
    """Load 8-bit or 16-bit RGBA PNG into float32 array in [0, 1] with shape (H, W, 4)."""
    if cv2 is not None:
        raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4:
            rgba = raw[:, :, [2, 1, 0, 3]]
            if rgba.dtype == np.uint16:
                return rgba.astype(np.float32) / 65535.0
            return rgba.astype(np.float32) / 255.0

    im = Image.open(png_path).convert("RGBA")
    return np.asarray(im, dtype=np.float32) / 255.0


def block_color_vote(
    rgba: np.ndarray,
    cell_w: int,
    cell_h: int,
    ss: int,
    levels: int = 12,
    cover: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Downsample supersampled (cell_h*ss, cell_w*ss, 4) float01 image via Block Color Voting.
    Computes voting strictly on solid cells for 6x-10x speed with zero memory bloat.
    """
    blocks = rgba.reshape(cell_h, ss, cell_w, ss, 4).transpose(0, 2, 1, 3, 4).reshape(cell_h, cell_w, ss * ss, 4)
    alpha = blocks[..., 3]
    opaque = alpha >= 0.5
    solid = opaque.mean(axis=2) >= cover

    out = np.zeros((cell_h, cell_w, 4), dtype=np.float32)
    win_mask = np.zeros((cell_h, cell_w, ss * ss), dtype=bool)
    if not solid.any():
        return out, win_mask, solid

    # Vectorize strictly over solid cells (typically <20% of frame)
    s_blocks = blocks[solid]          # (M, n_sub, 4)
    s_rgb = s_blocks[..., :3]         # (M, n_sub, 3)
    s_op = s_blocks[..., 3] >= 0.5    # (M, n_sub)
    s_q = np.clip((s_rgb * (levels - 1) + 0.5).astype(np.int32), 0, levels - 1)
    s_codes = np.where(
        s_op,
        s_q[..., 0] * (levels * levels) + s_q[..., 1] * levels + s_q[..., 2],
        -1,
    )

    eq = (s_codes[:, :, None] == s_codes[:, None, :]) & s_op[:, :, None] & s_op[:, None, :]
    counts = eq.sum(axis=2)
    best_idx = np.argmax(counts, axis=1)
    win_code = np.take_along_axis(s_codes, best_idx[:, None], axis=1)[:, 0]
    s_win = (s_codes == win_code[:, None]) & s_op

    win_count = np.maximum(1, s_win.sum(axis=1))[:, None].astype(np.float32)
    mean_rgb = (s_rgb * s_win[:, :, None]).sum(axis=1) / win_count

    out[solid, :3] = mean_rgb
    out[solid, 3] = 1.0
    win_mask[solid] = s_win
    return out, win_mask, solid


def downsample_normal(
    norm_raw: np.ndarray,
    full_solid: np.ndarray,
    win_mask: np.ndarray,
    ss: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Downsample 16-bit upright billboard normal render using exact winning sub-pixel mask
    from Block Color Voting. Emissive VFX / trail pixels where normal raw is empty stay
    transparent (excluded from Normal Map so 2D scene lights only shade solid geometry).
    """
    cell_h, cell_w = full_solid.shape
    blocks = norm_raw.reshape(cell_h, ss, cell_w, ss, 4).transpose(0, 2, 1, 3, 4).reshape(cell_h, cell_w, ss * ss, 4)
    n_opaque = blocks[..., 3] >= 0.5
    n_vecs = blocks[..., :3] * 2.0 - 1.0

    # Prefer winning mask sub-pixels where normal render is also opaque; fall back to all opaque normal sub-pixels
    sel = win_mask & n_opaque
    has_sel = sel.any(axis=2)
    has_any_n = n_opaque.any(axis=2) & full_solid
    use_mask = np.where(has_sel[:, :, None], sel, np.where(has_any_n[:, :, None], n_opaque, False))

    valid_geom = has_any_n
    trail_only = full_solid & (~valid_geom)

    cnt = np.maximum(1, use_mask.sum(axis=2))[:, :, None].astype(np.float32)
    n_avg = (n_vecs * use_mask[:, :, :, None]).sum(axis=2) / cnt
    norm_len = np.linalg.norm(n_avg, axis=2, keepdims=True)
    n_unit = np.where(norm_len > 1e-4, n_avg / np.maximum(norm_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    n_enc = np.clip(n_unit * 0.5 + 0.5, 0.0, 1.0)

    out = np.zeros((cell_h, cell_w, 4), dtype=np.float32)
    out[valid_geom, :3] = n_enc[valid_geom]
    out[valid_geom, 3] = 1.0
    return out, trail_only


def srgb_to_oklab(rgb01: np.ndarray) -> np.ndarray:
    """Exact Björn Ottosson sRGB [0,1] -> OKLab conversion (vectorized)."""
    c = np.clip(rgb01, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(0.0, l))
    m_ = np.cbrt(np.maximum(0.0, m))
    s_ = np.cbrt(np.maximum(0.0, s))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, A, B], axis=-1)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * A + 0.2158037573 * B
    m_ = L - 0.1055613458 * A - 0.0638541728 * B
    s_ = L - 0.0894841775 * A - 1.2914855480 * B
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0)


def kmeans_oklab(samples_rgb: np.ndarray, k: int, seed: int = 42, max_iters: int = 25) -> np.ndarray:
    """Deterministic seeded k-means++ in OKLab returning (k, 3) uint8 RGB palette."""
    if len(samples_rgb) == 0 or k <= 0:
        return np.zeros((0, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    # Deduplicate weighted samples by quantizing slightly or random subsampling for speed
    if len(samples_rgb) > 40000:
        idx = rng.choice(len(samples_rgb), size=40000, replace=False)
        samples_rgb = samples_rgb[idx]
    pts = srgb_to_oklab(samples_rgb).astype(np.float32)
    uniq = np.unique((samples_rgb * 255.0 + 0.5).astype(np.uint8), axis=0)
    if len(uniq) <= k:
        return uniq

    # k-means++ init
    centers = np.empty((k, 3), dtype=np.float32)
    first = int(rng.integers(0, len(pts)))
    centers[0] = pts[first]
    dist_sq = np.sum((pts - centers[0]) ** 2, axis=1)
    for c_idx in range(1, k):
        total = float(dist_sq.sum())
        if total <= 1e-12:
            centers[c_idx] = pts[int(rng.integers(0, len(pts)))]
        else:
            probs = dist_sq / total
            choice = int(rng.choice(len(pts), p=probs))
            centers[c_idx] = pts[choice]
        d_new = np.sum((pts - centers[c_idx]) ** 2, axis=1)
        dist_sq = np.minimum(dist_sq, d_new)

    for _ in range(max_iters):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(d2, axis=1)
        new_centers = centers.copy()
        for ci in range(k):
            mask = labels == ci
            if mask.any():
                new_centers[ci] = pts[mask].mean(axis=0)
        if np.max(np.abs(new_centers - centers)) < 1e-4:
            centers = new_centers
            break
        centers = new_centers

    rgb_centers = np.clip(oklab_to_srgb(centers) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.unique(rgb_centers, axis=0)


def snap_to_palette(rgba01: np.ndarray, palette_lab: np.ndarray, palette_rgb01: np.ndarray) -> np.ndarray:
    out = rgba01.copy()
    solid = out[..., 3] >= 0.5
    if not solid.any() or len(palette_lab) == 0:
        return out
    pts = srgb_to_oklab(out[solid, :3])
    d2 = np.sum((pts[:, None, :] - palette_lab[None, :, :]) ** 2, axis=2)
    nearest = np.argmin(d2, axis=1)
    out[solid, :3] = palette_rgb01[nearest]
    out[solid, 3] = 1.0
    out[~solid, :] = 0.0
    return out


def apply_1px_outline(rgba01: np.ndarray, px_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Apply crisp 4-connected 1px outline outside solid pixels; return (uint8 RGBA, outline_mask)."""
    h, w, _ = rgba01.shape
    solid = rgba01[..., 3] >= 0.5
    rgb_u8 = np.clip(rgba01[..., :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_u8 = np.zeros((h, w, 4), dtype=np.uint8)
    out_u8[solid, :3] = rgb_u8[solid]
    out_u8[solid, 3] = 255

    if int(px_cfg.get("outline_px", 1)) <= 0:
        return out_u8, np.zeros((h, w), dtype=bool)

    up = np.zeros_like(solid); up[1:, :] = solid[:-1, :]
    down = np.zeros_like(solid); down[:-1, :] = solid[1:, :]
    left = np.zeros_like(solid); left[:, 1:] = solid[:, :-1]
    right = np.zeros_like(solid); right[:, :-1] = solid[:, 1:]
    nbr_any = up | down | left | right
    outline_mask = nbr_any & (~solid)

    mode = px_cfg.get("outline_mode", "auto_dark")
    fixed_rgb = hex_to_rgb(px_cfg.get("outline_fixed_hex", "#141018"))
    if mode == "fixed":
        out_u8[outline_mask, :3] = np.clip(fixed_rgb, 0, 255).astype(np.uint8)
    else:
        dark_fac = float(px_cfg.get("outline_dark_factor", 0.35))
        rgb_f = rgb_u8.astype(np.float32)
        acc = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w, 1), dtype=np.float32)
        # Neighbor contributions
        m_u = up
        acc[1:, :] += np.where(m_u[1:, :, None], rgb_f[:-1, :], 0.0)
        cnt[1:, :] += m_u[1:, :, None].astype(np.float32)
        m_d = down
        acc[:-1, :] += np.where(m_d[:-1, :, None], rgb_f[1:, :], 0.0)
        cnt[:-1, :] += m_d[:-1, :, None].astype(np.float32)
        m_l = left
        acc[:, 1:] += np.where(m_l[:, 1:, None], rgb_f[:, :-1], 0.0)
        cnt[:, 1:] += m_l[:, 1:, None].astype(np.float32)
        m_r = right
        acc[:, :-1] += np.where(m_r[:, :-1, None], rgb_f[:, 1:], 0.0)
        cnt[:, :-1] += m_r[:, :-1, None].astype(np.float32)

        avg = acc / np.maximum(1.0, cnt)
        outline_col = np.clip(avg * dark_fac * 0.8 + fixed_rgb * 0.2, 0, 255).astype(np.uint8)
        out_u8[outline_mask, :3] = outline_col[outline_mask]

    out_u8[outline_mask, 3] = 255
    return out_u8, outline_mask


def save_palette_swatch(palette_u8: np.ndarray, out_path: Path) -> None:
    if len(palette_u8) == 0:
        return
    sw = 24
    cols = 12
    rows = int(math.ceil(len(palette_u8) / cols))
    img = Image.new("RGBA", (cols * sw, rows * sw), (24, 24, 28, 255))
    draw = ImageDraw.Draw(img)
    for i, rgb in enumerate(palette_u8):
        r, c = divmod(i, cols)
        x0, y0 = c * sw, r * sw
        draw.rectangle([x0 + 1, y0 + 1, x0 + sw - 2, y0 + sw - 2], fill=(int(rgb[0]), int(rgb[1]), int(rgb[2]), 255))
    img.save(out_path)


def save_gif(frames_rgba: list[np.ndarray], out_path: Path, fps: float, scale: int = 4, bg_rgb=(26, 29, 36)) -> None:
    if not frames_rgba:
        return
    dur_ms = max(20, int(round(1000.0 / fps)))
    pil_frames = []
    for arr in frames_rgba:
        im = Image.fromarray(arr, "RGBA")
        if scale != 1:
            im = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
        if bg_rgb is not None:
            canvas = Image.new("RGBA", im.size, (*bg_rgb, 255))
            canvas.alpha_composite(im)
            pil_frames.append(canvas.convert("RGB"))
        else:
            pil_frames.append(im)
    if bg_rgb is not None:
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=dur_ms,
            loop=0,
            optimize=False,
        )
    else:
        pil_frames[0].save(
            out_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=dur_ms,
            loop=0,
            disposal=2,
        )


def build_contact_sheet(
    rows_data: list[tuple[str, list[np.ndarray]]],
    feet_point: list[int],
    out_path: Path,
    scale: int = 3,
    bg_rgb=(26, 29, 36),
) -> None:
    if not rows_data:
        return
    h, w, _ = rows_data[0][1][0].shape
    cw, ch = w * scale, h * scale
    label_w = 170
    max_cols = max(len(r[1]) for r in rows_data)
    pad = 4
    total_w = label_w + max_cols * (cw + pad) + pad
    total_h = 28 + len(rows_data) * (ch + pad) + pad

    canvas = Image.new("RGBA", (total_w, total_h), (*bg_rgb, 255))
    draw = ImageDraw.Draw(canvas)
    fx = feet_point[0] * scale
    fy = feet_point[1] * scale

    for ri, (label, frames) in enumerate(rows_data):
        y0 = 28 + ri * (ch + pad)
        draw.text((8, y0 + ch // 2 - 6), label, fill=(225, 225, 235, 255))
        for ci, arr in enumerate(frames):
            x0 = label_w + ci * (cw + pad)
            cell_bg = Image.new("RGBA", (cw, ch), (36, 40, 50, 255))
            im = Image.fromarray(arr, "RGBA").resize((cw, ch), Image.Resampling.NEAREST)
            cell_bg.alpha_composite(im)
            canvas.paste(cell_bg, (x0, y0))
            draw.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], outline=(55, 62, 75, 255))
            # Tiny red crosshair at feet_point
            cx, cy = x0 + fx, y0 + fy
            draw.line([cx - 4, cy, cx + 4, cy], fill=(235, 65, 65, 220), width=1)
            draw.line([cx, cy - 4, cx, cy + 4], fill=(235, 65, 65, 220), width=1)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="SpriteTurntable: sprite packing")
    parser.add_argument("--job", required=True, help="Path to job config JSON")
    args = parser.parse_args()

    job_path = Path(args.job).resolve()
    base_cfg_path = Path(__file__).resolve().parent / "defaults.json"
    cfg = deep_merge(
        json.loads(base_cfg_path.read_text(encoding="utf-8")),
        json.loads(job_path.read_text(encoding="utf-8")),
    )

    out_dir = Path(cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_meta_path = Path(cfg["source_batch_meta"]).resolve() if cfg.get("source_batch_meta") else (out_dir / "batch_meta.json")
    meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["raw_frames_dir"]).resolve() if cfg.get("raw_frames_dir") else (out_dir / "raw_frames")
    char_name = cfg.get("character", meta["character"])

    old_w, old_h = int(meta["cell_size"][0]), int(meta["cell_size"][1])
    old_ss = int(meta["supersample"])
    raw_w, raw_h = old_w * old_ss, old_h * old_ss

    req_cell = cfg.get("framing", {}).get("cell_size", meta["cell_size"])
    cell_w, cell_h = int(req_cell[0]), int(req_cell[1])
    assert raw_w % cell_w == 0 and raw_h % cell_h == 0, f"Raw {raw_w}x{raw_h} not divisible by cell {cell_w}x{cell_h}"
    ss_x, ss_y = raw_w // cell_w, raw_h // cell_h
    assert ss_x == ss_y, f"Non-uniform supersample: {ss_x} vs {ss_y}"
    ss = ss_x

    if (cell_w, cell_h) != (old_w, old_h):
        meta = dict(meta)
        meta["character"] = char_name
        meta["cell_size"] = [cell_w, cell_h]
        meta["supersample"] = ss
        meta["feet_point"] = [
            int(round(meta["feet_point"][0] * cell_w / float(old_w))),
            int(round(meta["feet_point"][1] * cell_h / float(old_h))),
        ]
        meta["px_per_m"] = round(float(max(cell_w, cell_h)) / float(meta["ortho_scale"]), 4)
        (out_dir / "batch_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    dirs = meta["directions"]
    anims = meta["animations"]
    layers = list(meta["layers"])
    export_normal = bool(meta["export_normal_map"])
    px_cfg = cfg["pixel_art"]
    exp_cfg = cfg["export"]
    levels = int(px_cfg.get("vote_levels", 12))
    cover = float(px_cfg.get("vote_cover", 0.45))
    vfx_cover = float(px_cfg.get("vfx_vote_cover", 0.24))
    vfx_layers_set = {"vfx_back", "vfx_front"}
    char_layers = [ly for ly in layers if ly not in vfx_layers_set]
    vfx_layers = [ly for ly in layers if ly in vfx_layers_set]

    # Step 1: Block Color Vote every raw frame across layers + matched normal downsample
    voted: dict[str, dict[tuple[str, int, int], np.ndarray]] = {ly: {} for ly in layers}
    voted_normals: dict[tuple[str, int, int], np.ndarray] = {}
    trail_only_mask_map: dict[tuple[str, int, int], np.ndarray] = {}

    full_body_samples = []
    full_trail_samples = []
    vfx_samples = []

    for anim in anims:
        cname = anim["name"]
        n_frames = int(anim["frames"])
        for d in dirs:
            di = int(d["index"])
            for fi in range(n_frames):
                key = (cname, di, fi)
                win_mask_full = None
                solid_full = None
                for ly in layers:
                    fpath = raw_dir / ly / f"{cname}_d{di:02d}_f{fi:03d}.png"
                    arr = load_rgba_float01(fpath)
                    ly_cov = vfx_cover if ly in vfx_layers_set else cover
                    down, win_m, solid_m = block_color_vote(arr, cell_w, cell_h, ss, levels=levels, cover=ly_cov)
                    voted[ly][key] = down
                    if ly == "full":
                        win_mask_full = win_m
                        solid_full = solid_m
                    if ly in vfx_layers_set and solid_m.any():
                        vfx_samples.append(down[solid_m, :3])

                if export_normal and solid_full is not None:
                    npath = raw_dir / "normal" / f"{cname}_d{di:02d}_f{fi:03d}.png"
                    narr = load_rgba_float01(npath)
                    ndown, tmask = downsample_normal(narr, solid_full, win_mask_full, ss)
                    voted_normals[key] = ndown
                    trail_only_mask_map[key] = tmask

                if "full" in voted:
                    fdown = voted["full"][key]
                    fsolid = fdown[..., 3] >= 0.5
                    tmask = trail_only_mask_map.get(key)
                    if tmask is not None and tmask.any():
                        body_m = fsolid & (~tmask)
                        if body_m.any():
                            full_body_samples.append(fdown[body_m, :3])
                        full_trail_samples.append(fdown[tmask, :3])
                    elif fsolid.any():
                        full_body_samples.append(fdown[fsolid, :3])

    # Step 2: Build global batch OKLab limited palettes (separate glow palette for VFX layers!)
    palette_enabled = bool(px_cfg.get("palette_enabled", True))
    palette_hex: list[str] = []
    if palette_enabled and full_body_samples:
        total_k = int(px_cfg.get("palette_colors", 24))
        trail_k = int(px_cfg.get("palette_preserve_trail_colors", 3)) if full_trail_samples else 0
        body_k = max(4, total_k - trail_k)
        body_cat = np.concatenate(full_body_samples, axis=0)
        pal_body_u8 = kmeans_oklab(body_cat, body_k, seed=42)
        if trail_k > 0 and full_trail_samples:
            trail_cat = np.concatenate(full_trail_samples, axis=0)
            pal_trail_u8 = kmeans_oklab(trail_cat, trail_k, seed=99)
            pal_u8 = np.unique(np.concatenate([pal_body_u8, pal_trail_u8], axis=0), axis=0)
        else:
            pal_u8 = pal_body_u8

        pal_rgb01 = pal_u8.astype(np.float32) / 255.0
        pal_lab = srgb_to_oklab(pal_rgb01)
        palette_hex = [rgb_to_hex(c) for c in pal_u8]
        save_palette_swatch(pal_u8, out_dir / "palette.png")

        for ly in char_layers:
            for key, arr in voted[ly].items():
                voted[ly][key] = snap_to_palette(arr, pal_lab, pal_rgb01)

    if palette_enabled and vfx_layers and vfx_samples:
        vfx_k = int(px_cfg.get("vfx_palette_colors", 12))
        vfx_cat = np.concatenate(vfx_samples, axis=0)
        vfx_pal_u8 = kmeans_oklab(vfx_cat, vfx_k, seed=77)
        vfx_pal_rgb01 = vfx_pal_u8.astype(np.float32) / 255.0
        vfx_pal_lab = srgb_to_oklab(vfx_pal_rgb01)
        save_palette_swatch(vfx_pal_u8, out_dir / "palette_vfx.png")
        for ly in vfx_layers:
            for key, arr in voted[ly].items():
                voted[ly][key] = snap_to_palette(arr, vfx_pal_lab, vfx_pal_rgb01)

    # Step 3: Apply 1-dot 4-connected outline ONLY to non-VFX layers; keep VFX pure glow without black outlines!
    final_layers: dict[str, dict[tuple[str, int, int], np.ndarray]] = {ly: {} for ly in layers}
    final_normals: dict[tuple[str, int, int], np.ndarray] = {}

    for anim in anims:
        cname = anim["name"]
        for d in dirs:
            di = int(d["index"])
            for fi in range(int(anim["frames"])):
                key = (cname, di, fi)
                for ly in char_layers:
                    u8, _ = apply_1px_outline(voted[ly][key], px_cfg)
                    final_layers[ly][key] = u8

                for ly in vfx_layers:
                    varr = voted[ly][key]
                    vu8 = np.zeros((cell_h, cell_w, 4), dtype=np.uint8)
                    vsolid = varr[..., 3] >= 0.5
                    vu8[vsolid, :3] = np.clip(varr[vsolid, :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
                    vu8[vsolid, 3] = 255
                    final_layers[ly][key] = vu8

                if "full" in final_layers and vfx_layers:
                    comp = np.zeros((cell_h, cell_w, 4), dtype=np.uint8)
                    if "vfx_back" in final_layers:
                        vb = final_layers["vfx_back"][key]
                        m = vb[..., 3] > 0
                        comp[m] = vb[m]
                    fc = final_layers["full"][key]
                    mc = fc[..., 3] > 0
                    comp[mc] = fc[mc]
                    if "vfx_front" in final_layers:
                        vf = final_layers["vfx_front"][key]
                        mf = vf[..., 3] > 0
                        comp[mf] = vf[mf]
                    final_layers["full"][key] = comp

                if export_normal and key in voted_normals:
                    ndown = voted_normals[key]
                    nu8 = np.zeros((cell_h, cell_w, 4), dtype=np.uint8)
                    nsolid = ndown[..., 3] >= 0.5
                    nu8[nsolid, :3] = np.clip(ndown[nsolid, :3] * 255.0 + 0.5, 0, 255).astype(np.uint8)
                    nu8[nsolid, 3] = 255
                    if int(px_cfg.get("outline_px", 1)) > 0 and nsolid.any():
                        up = np.zeros_like(nsolid); up[1:, :] = nsolid[:-1, :]
                        down = np.zeros_like(nsolid); down[:-1, :] = nsolid[1:, :]
                        left = np.zeros_like(nsolid); left[:, 1:] = nsolid[:, :-1]
                        right = np.zeros_like(nsolid); right[:, :-1] = nsolid[:, 1:]
                        geom_outline = (up | down | left | right) & (~nsolid)
                        nu8[geom_outline, 0] = 128
                        nu8[geom_outline, 1] = 128
                        nu8[geom_outline, 2] = 255
                        nu8[geom_outline, 3] = 255
                    final_normals[key] = nu8

    # Step 4: Export Strips, Grid Sheets, Master Atlas + Aseprite JSON, _anim.txt, _spec.json
    max_w = int(exp_cfg.get("max_sheet_width", 8192))
    fps = float(meta["fps"])
    dur_ms = int(round(1000.0 / fps))

    all_export_maps: dict[str, dict[tuple[str, int, int], np.ndarray]] = dict(final_layers)
    if export_normal:
        all_export_maps["normal"] = final_normals

    strips_dir = out_dir / "strips"
    sheets_dir = out_dir / "sheets"
    atlas_dir = out_dir / "atlas"
    previews_dir = out_dir / "previews"
    qa_dir = out_dir / "qa"
    for p in (strips_dir, sheets_dir, atlas_dir, previews_dir, qa_dir):
        p.mkdir(parents=True, exist_ok=True)

    # Compute combined atlas layout (same row=anim*dir layout across every layer!)
    rows_meta = []
    max_frames_row = max(int(a["frames"]) for a in anims)
    for anim in anims:
        for d in dirs:
            rows_meta.append((anim["name"], d, int(anim["frames"])))

    atlas_w = min(max_w, max_frames_row * cell_w)
    # Place strips row by row sequentially in atlas; if row exceeds max_w, split into chunks
    atlas_entries = []  # (key, x, y, anim_name, dir_name)
    cur_y = 0
    for anim_name, d, n_f in rows_meta:
        di = int(d["index"])
        max_cols_row = max(1, max_w // cell_w)
        col_x = 0
        for fi in range(n_f):
            if col_x >= max_cols_row:
                cur_y += cell_h
                col_x = 0
            atlas_entries.append(((anim_name, di, fi), col_x * cell_w, cur_y, anim_name, d["name"]))
            col_x += 1
        cur_y += cell_h
    atlas_h = cur_y

    for exp_name, f_map in all_export_maps.items():
        # 1) Horizontal strips per anim & dir (auto-split at max_sheet_width)
        s_sub = strips_dir / exp_name
        sh_sub = sheets_dir / exp_name
        s_sub.mkdir(parents=True, exist_ok=True)
        sh_sub.mkdir(parents=True, exist_ok=True)

        for anim in anims:
            aname = anim["name"]
            nf = int(anim["frames"])
            # Grid sheet (rows=dirs, cols=frames)
            grid_im = Image.new("RGBA", (nf * cell_w, len(dirs) * cell_h), (0, 0, 0, 0))
            for r_idx, d in enumerate(dirs):
                di = int(d["index"])
                frames_list = [f_map[(aname, di, fi)] for fi in range(nf)]
                max_per_strip = max(1, max_w // cell_w)
                if nf <= max_per_strip:
                    strip_im = Image.new("RGBA", (nf * cell_w, cell_h), (0, 0, 0, 0))
                    for fi, arr in enumerate(frames_list):
                        strip_im.paste(Image.fromarray(arr, "RGBA"), (fi * cell_w, 0))
                    strip_im.save(s_sub / f"{aname}_d{di:02d}.png")
                else:
                    part = 1
                    for start in range(0, nf, max_per_strip):
                        chunk = frames_list[start : start + max_per_strip]
                        strip_im = Image.new("RGBA", (len(chunk) * cell_w, cell_h), (0, 0, 0, 0))
                        for ci, arr in enumerate(chunk):
                            strip_im.paste(Image.fromarray(arr, "RGBA"), (ci * cell_w, 0))
                        strip_im.save(s_sub / f"{aname}_d{di:02d}_part{part}.png")
                        part += 1
                for fi, arr in enumerate(frames_list):
                    grid_im.paste(Image.fromarray(arr, "RGBA"), (fi * cell_w, r_idx * cell_h))
            grid_im.save(sh_sub / f"{aname}_sheet.png")

        # 2) Master atlas PNG + Aseprite JSON
        atlas_im = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
        ase_frames = {}
        tag_ranges: dict[str, list[int]] = {}
        for idx, (key, ax, ay, aname, dname) in enumerate(atlas_entries):
            arr = f_map[key]
            atlas_im.paste(Image.fromarray(arr, "RGBA"), (ax, ay))
            fname = f"{aname}_{dname}_{key[2]:03d}"
            ase_frames[fname] = {
                "frame": {"x": ax, "y": ay, "w": cell_w, "h": cell_h},
                "rotated": False,
                "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": cell_w, "h": cell_h},
                "sourceSize": {"w": cell_w, "h": cell_h},
                "duration": dur_ms,
            }
            tag = f"{aname}_{dname}"
            if tag not in tag_ranges:
                tag_ranges[tag] = [idx, idx]
            else:
                tag_ranges[tag][1] = idx

        atlas_png_name = f"{char_name}_{exp_name}.png"
        atlas_im.save(atlas_dir / atlas_png_name)
        ase_json = {
            "frames": ase_frames,
            "meta": {
                "app": "SpriteTurntable",
                "version": "1.0",
                "image": atlas_png_name,
                "format": "RGBA8888",
                "size": {"w": atlas_w, "h": atlas_h},
                "scale": "1",
                "frameTags": [
                    {"name": tname, "from": r[0], "to": r[1], "direction": "forward"}
                    for tname, r in tag_ranges.items()
                ],
            },
        }
        (atlas_dir / f"{char_name}_{exp_name}.aseprite.json").write_text(
            json.dumps(ase_json, indent=2), encoding="utf-8"
        )

    # Step 5: Write _spec.json and _anim.txt
    spec = dict(meta)
    spec.update({
        "palette_enabled": palette_enabled,
        "palette_colors_actual": len(palette_hex),
        "palette_hex": palette_hex,
        "outline_px": int(px_cfg.get("outline_px", 1)),
        "outline_mode": px_cfg.get("outline_mode", "auto_dark"),
        "vote_levels": levels,
        "vote_cover": cover,
        "duration_ms": dur_ms,
        "atlas_size": [atlas_w, atlas_h],
    })
    (out_dir / f"{char_name}_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    anim_lines = [
        f"character: {char_name}",
        f"camera_preset: {meta['camera_preset']} (pitch={meta['pitch_deg']} deg)",
        f"directions: {len(dirs)} -> {[d['name'] for d in dirs]}",
        f"cell_size: {cell_w}x{cell_h}  feet_point: {meta['feet_point']}  fps: {fps} ({dur_ms} ms)",
        f"px_per_m: {meta['px_per_m']}  ortho_scale: {meta['ortho_scale']}",
        "",
        "animations:",
    ]
    for anim in anims:
        anim_lines.append(
            f"  - {anim['name']}: frames={anim['frames']}, loop={anim['loop']}, duration={anim['frames']*dur_ms}ms"
        )
    (out_dir / f"{char_name}_anim.txt").write_text("\n".join(anim_lines) + "\n", encoding="utf-8")

    # Step 6: Preview GIFs + QA Contact Sheets (dynamically capped for larger cell sizes)
    max_dim = max(cell_w, cell_h)
    gif_scale = max(1, min(int(exp_cfg.get("gif_scale", 4)), max(1, 512 // max_dim)))
    full_map = final_layers["full"]
    for anim in anims:
        aname = anim["name"]
        nf = int(anim["frames"])
        d0_frames = [full_map[(aname, 0, fi)] for fi in range(nf)]
        save_gif(d0_frames, previews_dir / f"{aname}_d0.gif", fps=fps, scale=gif_scale, bg_rgb=(26, 29, 36))
        save_gif(d0_frames, previews_dir / f"{aname}_d0_transparent.gif", fps=fps, scale=gif_scale, bg_rgb=None)
        if len(dirs) > 2:
            d2_frames = [full_map[(aname, 2, fi)] for fi in range(nf)]
            save_gif(d2_frames, previews_dir / f"{aname}_d2_W.gif", fps=fps, scale=gif_scale, bg_rgb=(26, 29, 36))
        elif len(dirs) == 2:
            d1_frames = [full_map[(aname, 1, fi)] for fi in range(nf)]
            save_gif(d1_frames, previews_dir / f"{aname}_d1_W.gif", fps=fps, scale=gif_scale, bg_rgb=(26, 29, 36))

    # Turntable GIF (idle frame 0 spinning through all dirs)
    turn_frames = [full_map[(anims[0]["name"], int(d["index"]), 0)] for d in dirs]
    save_gif(turn_frames, previews_dir / "idle_turntable.gif", fps=min(6.0, fps), scale=gif_scale, bg_rgb=(26, 29, 36))

    # Contact Sheets
    color_rows = []
    normal_rows = []
    for anim in anims:
        aname = anim["name"]
        nf = int(anim["frames"])
        for d in dirs:
            di = int(d["index"])
            lbl = f"{aname} [{di}:{d['name']}]"
            color_rows.append((lbl, [full_map[(aname, di, fi)] for fi in range(nf)]))
            if export_normal:
                normal_rows.append((lbl, [final_normals[(aname, di, fi)] for fi in range(nf)]))

    contact_scale = max(1, 256 // max_dim)
    if len(color_rows) > 8 and max_dim >= 192:
        contact_scale = 1
    build_contact_sheet(color_rows, meta["feet_point"], qa_dir / "qa_contact_color.png", scale=contact_scale)
    if export_normal and normal_rows:
        build_contact_sheet(normal_rows, meta["feet_point"], qa_dir / "qa_contact_normal.png", scale=contact_scale)

    # Layer comparison sheet (full / body_only / weapon_only / normal side-by-side on key frames)
    layer_rows = []
    slash_anim = [a for a in anims if "slash" in a["name"].lower()]
    ref_anim = slash_anim[0] if slash_anim else anims[-1]
    nf = int(ref_anim["frames"])
    key_fs = sorted(list({0, max(0, nf // 3), max(0, nf // 2), min(nf - 1, max(0, nf // 2 + 1)), max(0, nf - 1)}))
    show_dirs = [0, 2] if len(dirs) >= 4 else [d["index"] for d in dirs]
    for di in show_dirs:
        dname = dirs[di]["name"]
        for ly in layers:
            layer_rows.append((f"{ref_anim['name']} {dname} [{ly}]", [final_layers[ly][(ref_anim["name"], di, fi)] for fi in key_fs]))
        if export_normal:
            layer_rows.append((f"{ref_anim['name']} {dname} [normal]", [final_normals[(ref_anim["name"], di, fi)] for fi in key_fs]))
    layer_scale = max(1, 384 // max_dim)
    build_contact_sheet(layer_rows, meta["feet_point"], qa_dir / "qa_contact_layers.png", scale=layer_scale)

    print(f"PIXELIZE_OK out={out_dir} palette_colors={len(palette_hex)} atlas={atlas_w}x{atlas_h}")


if __name__ == "__main__":
    main()
