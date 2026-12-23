""" =============================================================================
Full-HD (1920x1080) 3D Scientific Movie Builder (Visualization Only)
=============================================================================
Reads saved simulation data (.npy and .csv files in output/) and renders a
clean 1080p MP4 with:
  - Steady, constant time advancement throughout the entire merger
  - Rotating 3D celestial-sphere starfield (skybox) and 3D orbital-plane grid
  - Plain-English scientific telemetry card
  - Auto-sized pop-up cards embedding the 3D SPH star-collision replays

Usage:
  python3 make_movie.py                 # uses run_name from config.txt
  python3 make_movie.py m30_merger      # renders a specific run label
============================================================================= """
import argparse
import ctypes
from functools import lru_cache
import glob
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom

from config_io import load_config

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 25

FONT_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"
FONT_MED = "/usr/share/fonts/truetype/lato/Lato-Medium.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

SPH_HOURS = 0.4425
SPH_KELVIN = 0.6 * 1.6735e-27 / 1.380649e-23 * (436800.0 ** 2)
SPH_HEAT = LinearSegmentedColormap.from_list("heat", plt.colormaps["inferno"](np.linspace(0.3, 1.0, 256)))
SPH_HEAT_RANGE = LogNorm(1.0e6, 2.0e7, clip=True)
SPH_COLORS = SPH_HEAT(np.arange(256))[:, :3].astype(np.float32)


@lru_cache(maxsize=32)
def load_font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def load_sph_renderer():
    """Compile render.c (purely visual 3D gas splatting) on first use."""
    src = os.path.join(HERE, "render.c")
    lib = os.path.join(HERE, "render.so")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp",
             "-shared", "-fPIC", src, "-o", lib, "-lm"],
            check=True,
        )
    return ctypes.CDLL(lib)


def make_skybox(n_stars=2800, seed=7):
    """Fixed distant stars on the unit celestial sphere for true 3D parallax."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1.0, 1.0, n_stars)
    phi = rng.uniform(0.0, 2.0 * np.pi, n_stars)
    r = np.sqrt(1.0 - z ** 2)
    dirs = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    temp = rng.uniform(0.0, 1.0, n_stars)
    colors = np.column_stack([
        0.72 + 0.28 * temp,
        0.78 + 0.16 * (1.0 - np.abs(temp - 0.5)),
        1.00 - 0.30 * temp,
    ]).astype(np.float32)
    mag = (rng.uniform(0.15, 1.0, n_stars) ** 2.6).astype(np.float32) * 0.45
    return dirs, colors, mag


def cluster_camera(azim_deg, elev_deg):
    az = np.radians(azim_deg)
    el = np.radians(elev_deg)
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    toward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.cross(toward, right)
    return np.vstack([right, up, toward])


def project_points(pos, cam_rot, cam_dist, focal):
    rel = pos @ cam_rot.T
    depth = cam_dist - rel[:, 2]
    in_front = depth > 0.25
    scale = np.where(in_front, focal / np.maximum(depth, 0.25), 0.0)
    px = W * 0.5 + rel[:, 0] * scale
    py = H * 0.5 - rel[:, 1] * scale
    return px, py, depth, in_front


def draw_3d_reference_grid(img, cam_rot, cam_dist, focal):
    """Perspective-projected 3D orbital-plane reference grid (0.5 parsec squares)."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    coords = np.arange(-3.0, 3.001, 0.5)
    samples = np.linspace(-3.0, 3.0, 25)
    for c in coords:
        is_axis = abs(c) < 1e-6
        alpha = 52 if is_axis else 28
        col = (130, 165, 210, alpha) if is_axis else (110, 140, 180, alpha)
        width = 2 if is_axis else 1
        for pts in (
            np.column_stack([samples, np.full_like(samples, c), np.zeros_like(samples)]),
            np.column_stack([np.full_like(samples, c), samples, np.zeros_like(samples)]),
        ):
            px, py, _, ok = project_points(pts, cam_rot, cam_dist, focal)
            for k in range(len(samples) - 1):
                if ok[k] and ok[k + 1]:
                    draw.line((px[k], py[k], px[k + 1], py[k + 1]), fill=col, width=width)

    angles = np.linspace(0.0, 2.0 * np.pi, 96)
    for rad in (1.0, 2.0):
        pts = np.column_stack([rad * np.cos(angles), rad * np.sin(angles), np.zeros_like(angles)])
        px, py, _, ok = project_points(pts, cam_rot, cam_dist, focal)
        for k in range(len(angles) - 1):
            if ok[k] and ok[k + 1]:
                draw.line((px[k], py[k], px[k + 1], py[k + 1]), fill=(120, 155, 200, 34), width=1)

    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def render_cluster_frame(pos, cid, merged_step, removed_step, step_now, cam_rot, cam_dist, focal, skybox):
    """Render one 1080p cluster star-field frame with rotating skybox and 3D grid."""
    canvas = np.zeros((H, W, 3), dtype=np.float32)

    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    bg = (
        np.array([0.020, 0.026, 0.046], dtype=np.float32) * (1.0 - 0.35 * yy)
        + np.array([0.012, 0.016, 0.030], dtype=np.float32) * (0.35 * yy)
    )

    sky_dirs, sky_cols, sky_mag = skybox
    sky_cam = sky_dirs @ cam_rot.T
    in_front = sky_cam[:, 2] < -0.15
    s_scale = focal / np.maximum(-sky_cam[:, 2], 0.15)
    sx = np.floor(W * 0.5 + sky_cam[:, 0] * s_scale).astype(np.int32)
    sy = np.floor(H * 0.5 - sky_cam[:, 1] * s_scale).astype(np.int32)
    s_ok = in_front & (sx >= 1) & (sx < W - 1) & (sy >= 1) & (sy < H - 1)
    for ch in range(3):
        np.add.at(canvas[:, :, ch], (sy[s_ok], sx[s_ok]), sky_mag[s_ok] * sky_cols[s_ok, ch])

    sky_img = np.clip(bg + gaussian_filter(canvas, sigma=(0.6, 0.6, 0)), 0.0, 1.0)
    img = Image.fromarray((sky_img * 255).astype(np.uint8), mode="RGB")
    img = draw_3d_reference_grid(img, cam_rot, cam_dist, focal)

    alive = (removed_step < 0) | (step_now < removed_step)
    collided = alive & (merged_step >= 0) & (step_now >= merged_step)
    p = pos[alive]
    c = cid[alive]
    is_hit = collided[alive]

    px, py, depth, ok = project_points(p, cam_rot, cam_dist, focal)
    ix = np.floor(px).astype(np.int32)
    iy = np.floor(py).astype(np.int32)
    in_view = ok & (ix >= 2) & (ix < W - 2) & (iy >= 2) & (iy < H - 2)

    star_hdr = np.zeros((H, W, 3), dtype=np.float32)
    ix_v, iy_v = ix[in_view], iy[in_view]
    flat_v = iy_v * W + ix_v
    c_v = c[in_view]
    hit_v = is_hit[in_view]
    bright = np.clip((cam_dist / np.maximum(depth[in_view], 0.5)) ** 1.35, 0.35, 2.4) * 0.36

    for mask, rgb in (((~hit_v) & (c_v == 0), (0.34, 0.70, 1.00)),
                      ((~hit_v) & (c_v == 1), (1.00, 0.62, 0.28))):
        if mask.any():
            splat = np.bincount(flat_v[mask], weights=bright[mask], minlength=H * W).reshape(H, W)
            star_hdr[:, :, 0] += splat * rgb[0]
            star_hdr[:, :, 1] += splat * rgb[1]
            star_hdr[:, :, 2] += splat * rgb[2]

    sharp = gaussian_filter(star_hdr, sigma=(1.0, 1.0, 0))
    # Compute wide HDR halo glow on a 4x downsampled grid and upsample in float32 (~15x faster).
    small = star_hdr.reshape(H // 4, 4, W // 4, 4, 3).mean(axis=(1, 3))
    glow_small = gaussian_filter(small, sigma=(6.5 / 4.0, 6.5 / 4.0, 0))
    glow = zoom(glow_small, (4, 4, 1), order=1)
    stars_rgb = 1.0 - np.exp(-(1.8 * sharp + 2.3 * glow))

    base_f = np.asarray(img, dtype=np.float32) / 255.0
    combined = np.clip(base_f + stars_rgb * (1.0 - base_f * 0.65), 0.0, 1.0)
    img = Image.fromarray((combined * 255).astype(np.uint8), mode="RGB")

    if hit_v.any():
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for x0, y0 in zip(px[in_view][hit_v], py[in_view][hit_v]):
            for rad, alpha in ((16, 45), (9, 130), (4, 255)):
                col = (230, 255, 255, alpha) if rad == 4 else (95, 240, 255, alpha)
                draw.ellipse((x0 - rad, y0 - rad, x0 + rad, y0 + rad), fill=col)
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return img


def draw_hud(img, t_myr, sep_pc, flat, vrot, drift_pct, n_hits, n_stars,
             cam_rot, cam_dist, focal, paused_text=None):
    """Plain-English scientific HUD with clean telemetry card, 3D axis triad & legend."""
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    f_title = load_font(FONT_BOLD, 28)
    f_sub = load_font(FONT_MED, 17)
    f_mono = load_font(FONT_MONO, 16)
    f_small = load_font(FONT_MED, 16)
    f_axis = load_font(FONT_BOLD, 14)

    # Top title bar.
    draw.rectangle((0, 0, W, 68), fill=(8, 11, 20, 190))
    draw.line((0, 68, W, 68), fill=(80, 110, 155, 90), width=1)
    draw.text((32, 18), "Star-by-Star Globular Cluster Merger", fill=(242, 246, 255, 255), font=f_title)
    draw.text((530, 25), f"{n_stars:,} real stars  |  Two-level 3D FFT Poisson solver",
              fill=(165, 182, 210, 235), font=f_sub)
    if paused_text:
        draw.text((W - 32, 24), paused_text, fill=(105, 242, 255, 255), font=f_sub, anchor="ra")
    else:
        draw.text((W - 32, 24), f"Simulation time: {t_myr:5.2f} Myr",
                  fill=(235, 242, 255, 255), font=f_mono, anchor="ra")

    # Plain-English technical telemetry card.
    tx, ty, tw, th = 32, 92, 438, 162
    draw.rounded_rectangle((tx, ty, tx + tw, ty + th), radius=8,
                           fill=(10, 14, 24, 178), outline=(95, 130, 175, 110), width=1)
    flat_text = "Merging..." if sep_pc > 0.35 else f"{flat:.3f}"
    rows = [
        ("Globular Cluster Core Separation", f"{sep_pc:.2f} parsecs"),
        ("Merged cluster flattening", flat_text),
        ("Spin vs. random speed", f"{vrot:.3f}"),
        ("Energy drift", f"{drift_pct:.2f} %"),
        ("Star collisions", f"{n_hits:d}"),
    ]
    for idx, (lbl, val) in enumerate(rows):
        ry = ty + 14 + idx * 28
        draw.text((tx + 14, ry), lbl, fill=(175, 192, 218, 240), font=f_small)
        draw.text((tx + tw - 14, ry + 1), val, fill=(238, 244, 255, 255), font=f_mono, anchor="ra")

    # Bottom-left 3D axis triad + scale bar.
    ox, oy = 74, H - 84
    axis_len = 40.0
    for vec, col, lbl in (([1, 0, 0], (255, 120, 120, 230), "x"),
                          ([0, 1, 0], (120, 235, 155, 230), "y"),
                          ([0, 0, 1], (115, 185, 255, 230), "z")):
        v_cam = cam_rot @ np.array(vec, dtype=float)
        ex, ey = ox + v_cam[0] * axis_len, oy - v_cam[1] * axis_len
        draw.line((ox, oy, ex, ey), fill=col, width=2)
        draw.text((ex + (ex - ox) * 0.28, ey + (ey - oy) * 0.28), lbl, fill=col, font=f_axis, anchor="mm")

    bar_px = int(round(0.5 * focal / cam_dist))
    bx, by = 152, H - 46
    draw.line((bx, by, bx + bar_px, by), fill=(210, 222, 240, 220), width=2)
    draw.line((bx, by - 6, bx, by + 6), fill=(210, 222, 240, 220), width=2)
    draw.line((bx + bar_px, by - 6, bx + bar_px, by + 6), fill=(210, 222, 240, 220), width=2)
    draw.text((bx + bar_px // 2, by - 26), "0.5 parsec  (grid square = 0.5 pc)",
              fill=(200, 214, 234, 225), font=f_small, anchor="ma")

    # Bottom-right clean legend.
    n_each = n_stars // 2
    lx, ly = W - 535, H - 52
    for dx_off, col, lbl in ((0, (88, 178, 255), f"Cluster A ({n_each:,})"),
                             (180, (255, 160, 74), f"Cluster B ({n_each:,})"),
                             (360, (105, 242, 255), "Collided star")):
        draw.ellipse((lx + dx_off, ly + 4, lx + dx_off + 12, ly + 16), fill=col + (255,))
        draw.text((lx + dx_off + 19, ly), lbl, fill=(215, 225, 240, 235), font=f_small)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def sph_camera_axes(progress):
    turn = np.radians(-105.0 + 115.0 * progress)
    elev = np.radians(36.0)
    right = [-np.sin(turn), np.cos(turn), 0.0]
    toward = [np.cos(elev) * np.cos(turn), np.cos(elev) * np.sin(turn), np.sin(elev)]
    return np.array([right, np.cross(toward, right), toward], dtype=np.float32)


def render_sph_pair(frame, mass, first_count, progress, library, grid, cell, half_depth,
                    camera=14.0, opacity=200.0):
    view = sph_camera_axes(progress)
    x, y, z = view @ frame[:, :3].T
    size = camera / np.maximum(camera - z, 1.0)
    star_flag = (np.arange(len(mass)) >= first_count).astype(np.float32)
    heat = SPH_HEAT_RANGE(SPH_KELVIN * (2.0 / 3.0) * frame[:, 6]).astype(np.float32)
    parcels = np.array([x * size, y * size, z, frame[:, 8] * size, mass * (size ** 3), star_flag, heat], np.float32).T
    visible = (frame[:, 7] > 3.0e-5) & (np.abs(z) < half_depth + 1.0)
    parcels = np.ascontiguousarray(parcels[visible])

    nz, ny, nx = grid[0].shape[1:]
    picture = np.empty((2, ny, nx, 3), np.float32)
    c_float = ctypes.c_float
    ptr = lambda arr: np.ascontiguousarray(arr, np.float32).ctypes.data_as(ctypes.c_void_p)
    library.render(
        len(parcels), ptr(parcels), nx, ny, nz, c_float(cell), c_float(camera),
        ptr(view), c_float(opacity), ptr(SPH_COLORS), ptr(grid[0]), ptr(grid[1]), ptr(picture)
    )
    pics = (picture[:, 1:-1, 1:-1].clip(0, 1) * 255).astype(np.uint8)
    return pics[0], pics[1]


def build_sph_card(pic_left, pic_right, header, clock_text, footer_text):
    card_w, card_h = 1480, 740
    card = Image.new("RGB", (card_w, card_h), (14, 17, 25))
    draw = ImageDraw.Draw(card)
    f_head = load_font(FONT_BOLD, 23)
    f_clk = load_font(FONT_MONO, 21)
    f_sub = load_font(FONT_MED, 18)
    f_tiny = load_font(FONT_MED, 15)

    draw.rectangle((0, 0, card_w, 56), fill=(18, 24, 38))
    draw.line((0, 56, card_w, 56), fill=(85, 120, 165), width=1)
    draw.text((22, 14), header, fill=(105, 242, 255), font=f_head)
    draw.text((card_w - 22, 16), clock_text, fill=(255, 226, 132), font=f_clk, anchor="ra")

    pw, ph = 708, 540
    card.paste(Image.fromarray(pic_left).resize((pw, ph), Image.Resampling.BICUBIC), (20, 92))
    card.paste(Image.fromarray(pic_right).resize((pw, ph), Image.Resampling.BICUBIC), (752, 92))

    draw.text((20 + pw // 2, 64), "3D Outside View (colored by star of origin)", fill=(220, 230, 244), font=f_sub, anchor="ma")
    draw.text((752 + pw // 2, 64), "Top Half Cutaway: Internal Shock Temperature", fill=(220, 230, 244), font=f_sub, anchor="ma")

    cb_x, cb_y, cb_w, cb_h = 885, 644, 440, 14
    bar_rgb = (SPH_COLORS[np.linspace(0, 255, cb_w).astype(int)] * 255).astype(np.uint8)
    card.paste(Image.fromarray(np.repeat(bar_rgb[None, :, :], cb_h, axis=0), mode="RGB"), (cb_x, cb_y))
    draw.rectangle((cb_x, cb_y, cb_x + cb_w, cb_y + cb_h), outline=(140, 155, 180), width=1)
    draw.text((cb_x - 12, cb_y - 2), "1M K", fill=(195, 208, 228), font=f_tiny, anchor="ra")
    draw.text((cb_x + cb_w // 2, cb_y + 18), "4.5M K", fill=(195, 208, 228), font=f_tiny, anchor="ma")
    draw.text((cb_x + cb_w + 12, cb_y - 2), "20M K", fill=(195, 208, 228), font=f_tiny, anchor="la")
    draw.text((20 + pw // 2, 650), "Orbital grid square = 1 solar radius", fill=(175, 188, 210), font=f_tiny, anchor="ma")

    draw.rectangle((0, card_h - 54, card_w, card_h), fill=(18, 24, 38))
    draw.line((0, card_h - 54, card_w, card_h - 54), fill=(85, 120, 165), width=1)
    draw.text((card_w // 2, card_h - 36), footer_text, fill=(235, 242, 255), font=f_sub, anchor="ma")
    return card


def composite_popup(base_img, hit_xy, sph_card, frac, header_text, footer_text, reticle_radius=34):
    """Composite an auto-sized callout badge or 3D SPH pop-up card over a dimmed frame."""
    frac = float(np.clip(frac, 0.0, 1.0))
    ease = 1.0 - (1.0 - frac) ** 3
    hx, hy = hit_xy

    bg_arr = np.asarray(base_img, dtype=np.float32) * (1.0 - 0.58 * ease)
    out = Image.fromarray(bg_arr.astype(np.uint8), mode="RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    r = max(12, int(reticle_radius))
    draw.ellipse((hx - r, hy - r, hx + r, hy + r), outline=(105, 242, 255, 245), width=2)
    draw.ellipse((hx - 5, hy - 5, hx + 5, hy + 5), fill=(255, 255, 255, 255))
    for ang in (0, 90, 180, 270):
        rad = np.radians(ang)
        draw.line(
            (hx + (r + 4) * np.cos(rad), hy + (r + 4) * np.sin(rad),
             hx + (r + 14) * np.cos(rad), hy + (r + 14) * np.sin(rad)),
            fill=(105, 242, 255, 235), width=2
        )

    if ease > 0.02 and sph_card is not None:
        cw_full, ch_full = sph_card.size
        tx_full = (W - cw_full) // 2
        ty_full = (H - ch_full) // 2 + 16
        cw = max(32, int(round(cw_full * ease)))
        ch = max(20, int(round(ch_full * ease)))
        cx = int(round(hx + (tx_full + cw_full / 2 - hx) * ease - cw / 2))
        cy = int(round(hy + (ty_full + ch_full / 2 - hy) * ease - ch / 2))

        draw.line((hx, hy, cx, cy + ch // 2), fill=(105, 242, 255, int(160 * ease)), width=2)
        draw.line((hx, hy, cx + cw, cy + ch // 2), fill=(105, 242, 255, int(160 * ease)), width=2)
        draw.rounded_rectangle((cx - 6, cy - 6, cx + cw + 6, cy + ch + 6), radius=14,
                               fill=(8, 11, 20, int(242 * ease)), outline=(105, 242, 255, int(235 * ease)), width=2)
        out = Image.alpha_composite(out, ov)
        out.paste(sph_card.resize((cw, ch), Image.Resampling.BILINEAR), (cx, cy))
        return out.convert("RGB")

    # Auto-size the callout badge so text never overflows the border.
    f_badge = load_font(FONT_BOLD, 20)
    f_sub = load_font(FONT_MED, 17)
    w1 = draw.textbbox((0, 0), header_text, font=f_badge)[2]
    w2 = draw.textbbox((0, 0), footer_text, font=f_sub)[2]
    box_w = max(w1, w2) + 40
    bx = int(np.clip(hx + 46, 500, W - box_w - 30))
    by = int(np.clip(hy - 42, 92, H - 140))
    draw.rounded_rectangle((bx, by, bx + box_w, by + 76), radius=10,
                           fill=(10, 15, 26, 235), outline=(105, 242, 255, 225), width=2)
    draw.text((bx + 20, by + 12), header_text, fill=(105, 242, 255, 255), font=f_badge)
    draw.text((bx + 20, by + 42), footer_text, fill=(230, 238, 250, 255), font=f_sub)
    return Image.alpha_composite(out, ov).convert("RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", nargs="?", default=None, help="Run label (defaults to config.txt run_name)")
    parser.add_argument("--max-popups", type=int, default=6)
    parser.add_argument("--sub-steps", type=int, default=None,
                        help="Interpolated sub-frames per saved snapshot (default: 2 if frame_every<=8 else 3)")
    args = parser.parse_args()

    label = args.label or str(load_config(os.path.join(HERE, "config.txt"))["run_name"])
    out_dir = os.path.join(HERE, "output")

    frames = np.load(os.path.join(out_dir, f"frames_{label}.npy"), mmap_mode="r")
    meta = np.load(os.path.join(out_dir, f"meta_{label}.npz"))
    history = np.genfromtxt(os.path.join(out_dir, f"history_{label}.csv"), delimiter=",", names=True)

    cid = meta["cluster_id"]
    merged_step = meta["merged_step"]
    removed_step = meta["removed_step"]
    frame_every = int(meta["frame_every"])
    n_frames, n_stars, _ = frames.shape

    coll_path = os.path.join(out_dir, f"collisions_{label}.csv")
    coll_rows = {}
    if os.path.exists(coll_path):
        cdata = np.genfromtxt(coll_path, delimiter=",", names=True)
        if cdata.size > 0:
            for row in ([cdata] if cdata.ndim == 0 else cdata):
                coll_rows[int(row["hit_id"])] = row

    # Sort SPH pop-up metadata numerically by hit_id (so hit2 comes before hit10).
    meta_entries = []
    for meta_file in glob.glob(os.path.join(out_dir, f"sph_{label}_hit*_meta.npz")):
        smeta = np.load(meta_file)
        meta_entries.append((int(smeta["hit_id"]), smeta, meta_file))
    meta_entries.sort(key=lambda item: item[0])

    sph_popups = {}
    used_slots = set()
    cluster_seed = int(meta["random_seed"]) if "random_seed" in meta else None
    if args.max_popups > 0:
        for hid, smeta, meta_file in meta_entries:
            if hid not in coll_rows:
                continue
            row = coll_rows[hid]
            # Verify replay matches this run's collision table (guard against stale files from earlier runs).
            if abs(float(smeta["rp_solar"]) - float(row["rp_solar"])) > 1.0e-3:
                print(f"  Skipping stale SPH replay {os.path.basename(meta_file)} (r_p mismatch)", flush=True)
                continue
            if cluster_seed is not None and "random_seed" in smeta and int(smeta["random_seed"]) >= 0:
                if int(smeta["random_seed"]) != cluster_seed:
                    print(f"  Skipping stale SPH replay {os.path.basename(meta_file)} (seed mismatch)", flush=True)
                    continue
            hit_frame = min(int(round(int(row["step"]) / frame_every)), n_frames - 1)
            while hit_frame in used_slots and hit_frame + 1 < n_frames:
                hit_frame += 1
            while hit_frame in used_slots and hit_frame > 0:
                hit_frame -= 1
            used_slots.add(hit_frame)
            sph_popups[hit_frame] = (hid, row, smeta, meta_file.replace("_meta.npz", ""))
            if len(sph_popups) >= args.max_popups:
                break

    # Constant, steady time pace from start to finish.
    sub_steps = args.sub_steps if args.sub_steps is not None else (2 if frame_every <= 8 else 3)
    timeline = []
    for k in range(n_frames - 1):
        for s in range(sub_steps):
            timeline.append((k, s / sub_steps))
    timeline.append((n_frames - 1, 0.0))

    print(f"Rendering {len(timeline)} steady-pace 1080p frames + {len(sph_popups)} 3D SPH pop-up(s)...", flush=True)

    smooth_sigma = max(18.0, 18.0 * (20.0 / max(frame_every, 1)))
    sep_smooth = gaussian_filter1d(history["separation_pc"], sigma=smooth_sigma)
    cam_dists = np.clip(1.55 * sep_smooth + 1.45, 1.8, 5.8)
    focal = 1580.0
    skybox = make_skybox()
    sph_lib = load_sph_renderer() if sph_popups else None

    out_mp4 = os.path.join(out_dir, f"movie_{label}.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
         "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17",
         "-preset", "medium", "-movflags", "+faststart", out_mp4],
        stdin=subprocess.PIPE,
    )

    def write_frame(pil_img):
        ff.stdin.write(pil_img.tobytes())

    total_t = len(timeline)
    triggered = set()
    for t_idx, (k, alpha) in enumerate(timeline):
        k_next = min(k + 1, n_frames - 1)
        step_now = int(round((1.0 - alpha) * history["step"][k] + alpha * history["step"][k_next]))
        t_myr = float((1.0 - alpha) * history["time_myr"][k] + alpha * history["time_myr"][k_next])
        sep_pc = float((1.0 - alpha) * history["separation_pc"][k] + alpha * history["separation_pc"][k_next])
        flat = float((1.0 - alpha) * history["flattening"][k] + alpha * history["flattening"][k_next])
        vrot = float((1.0 - alpha) * history["vrot_sigma"][k] + alpha * history["vrot_sigma"][k_next])
        drift_pct = 100.0 * float((1.0 - alpha) * history["energy_drift"][k] + alpha * history["energy_drift"][k_next])
        hits_now = int(history["hits"][k])

        prog_all = t_idx / max(total_t - 1, 1)
        azim = -35.0 + 135.0 * prog_all
        elev = 24.0 + 7.0 * np.sin(2.0 * np.pi * prog_all)
        cam_rot = cluster_camera(azim, elev)
        cam_dist = float((1.0 - alpha) * cam_dists[k] + alpha * cam_dists[k_next])

        if alpha == 0.0 or k == k_next:
            pos = np.array(frames[k], dtype=np.float64)
        else:
            pos = (1.0 - alpha) * np.array(frames[k], dtype=np.float64) + alpha * np.array(frames[k_next], dtype=np.float64)

        base_img = render_cluster_frame(pos, cid, merged_step, removed_step, step_now, cam_rot, cam_dist, focal, skybox)
        framed = draw_hud(base_img, t_myr, sep_pc, flat, vrot, drift_pct, hits_now, n_stars, cam_rot, cam_dist, focal)

        if t_idx == 0:
            for _ in range(20):
                write_frame(framed)
        write_frame(framed)

        if alpha == 0.0 and k in sph_popups and k not in triggered:
            triggered.add(k)
            hid, row, smeta, prefix = sph_popups[k]
            star_i = int(row["i"])
            hx_arr, hy_arr, _, _ = project_points(pos[star_i:star_i + 1], cam_rot, cam_dist, focal)
            hit_xy = (float(np.clip(hx_arr[0], 90, W - 90)), float(np.clip(hy_arr[0], 110, H - 110)))

            m1, m2 = float(smeta["m1"]), float(smeta["m2"])
            rp_sol, v_inf = float(smeta["rp_solar"]), float(smeta["v_inf_kms"])
            rp_over_d = float(smeta["rp_over_d"])
            m_rem, esc = float(smeta["m_remnant"]), float(smeta["escaped_frac"])
            vkick, r90 = float(smeta["v_kick_mag_kms"]), float(smeta["r90_solar"])
            dt_sph = float(smeta["frame_interval"])
            first_c = int(smeta["first_count"])
            end_sep = float(smeta["separations"][-1])
            is_merged = bool(smeta["merged"]) if "merged" in smeta else (end_sep < 0.35)
            dur_h = float(smeta["duration_hours"]) if "duration_hours" in smeta else (len(smeta["separations"]) - 1) * dt_sph * SPH_HOURS

            sph_frames = np.load(f"{prefix}_frames.npy", mmap_mode="r")
            sph_mass = np.load(f"{prefix}_mass.npy")

            scale_box = 1.15 if not is_merged else (1.0 if (m1 + m2) > 1.3 else 0.7)
            half_w, half_h, half_d = 3.78 * scale_box, 2.88 * scale_box, 3.78 * scale_box
            cell = 0.0225 * scale_box
            shape = [4 * round(sz / cell / 2) for sz in (half_d, half_h, half_w)]
            sph_grid = (np.empty((3, *shape), np.float32), np.empty((3, *[s // 4 for s in shape]), np.float32))

            paused_hud = f"CLUSTER PAUSED  |  t = {float(row['time_myr']):.3f} Myr  |  Star Collision #{hid}"
            paused_base = draw_hud(base_img, t_myr, sep_pc, flat, vrot, drift_pct, hits_now, n_stars,
                                   cam_rot, cam_dist, focal, paused_text=paused_hud)

            two_e = float(smeta["two_e_kms2"]) if "two_e_kms2" in smeta else (v_inf ** 2)
            speed_label = "Bound encounter" if two_e < 0.0 else f"Arrival speed: {v_inf:.1f} km/s"
            if not is_merged:
                outcome = str(smeta["outcome"]) if "outcome" in smeta else "unbound_flyby"
                label_out = {
                    "merging": "Merging at cap",
                    "bound_binary": "Tidal-capture binary",
                }.get(outcome, "Unbound flyby")
                header = f"Grazing Star Encounter #{hid}  ({m1:.2f} + {m2:.2f} solar masses, 3D gas simulation)"
                sub_info = f"Closest approach: {rp_sol:.2f} solar radii ({100*rp_over_d:.0f}% of contact)   |   {speed_label}"
                rem_info = f"{dur_h:.1f}-hour outcome: {esc:.2%} gas escaped   |   {label_out} ({end_sep:.2f} solar radii apart)"
            else:
                header = f"Direct Star Merger #{hid}  ({m1:.2f} + {m2:.2f} solar masses, 3D gas simulation)"
                sub_info = f"Closest approach: {rp_sol:.2f} solar radii ({100*rp_over_d:.0f}% of contact)   |   {speed_label}"
                rem_info = f"Merged star: {m_rem:.2f} solar masses   |   Escaped gas: {esc:.1%}   |   90% radius: {r90:.1f} solar radii   |   Kick: {vkick:.1f} km/s"

            for p_idx in range(32):
                rad = 95.0 - 65.0 * (1.0 - (1.0 - p_idx / 31.0) ** 3)
                write_frame(composite_popup(paused_base, hit_xy, None, 0.0, header, sub_info, reticle_radius=rad))

            pl0, pr0 = render_sph_pair(np.array(sph_frames[0], float), sph_mass, first_c, 0.0,
                                       sph_lib, sph_grid, cell, half_d)
            card0 = build_sph_card(pl0, pr0, header, "Close-up clock:  0.0 hours", sub_info)
            for p_idx in range(1, 19):
                write_frame(composite_popup(paused_base, hit_xy, card0, p_idx / 18.0, header, sub_info))

            n_sph = len(sph_frames)
            play_idx = np.linspace(0, n_sph - 1, min(max(n_sph, 150), 185)).astype(int)
            last_card = card0
            for idx_num, sf in enumerate(play_idx):
                prog = idx_num / max(len(play_idx) - 1, 1)
                pl, pr = render_sph_pair(np.array(sph_frames[sf], float), sph_mass, first_c, prog,
                                         sph_lib, sph_grid, cell, half_d)
                hrs = min(sf * dt_sph * SPH_HOURS, dur_h)
                foot = rem_info if prog > 0.78 else sub_info
                last_card = build_sph_card(pl, pr, header, f"Close-up clock: {hrs:4.1f} hours", foot)
                write_frame(composite_popup(paused_base, hit_xy, last_card, 1.0, header, foot))

            final_comp = composite_popup(paused_base, hit_xy, last_card, 1.0, header, rem_info)
            for _ in range(40):
                write_frame(final_comp)

            for p_idx in range(17, -1, -1):
                write_frame(composite_popup(paused_base, hit_xy, last_card, p_idx / 18.0, header, rem_info))

            print(f"  Embedded 3D SPH pop-up for Collision #{hid} at t={t_myr:.3f} Myr", flush=True)

        if t_idx % 150 == 0:
            print(f"  timeline frame {t_idx:4d}/{total_t} (t={t_myr:.2f} Myr)", flush=True)

    ff.stdin.close()
    ff.wait()
    if ff.returncode != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ff.returncode}")
    print(f"Saved Full-HD movie: {out_mp4}")


if __name__ == "__main__":
    main()
