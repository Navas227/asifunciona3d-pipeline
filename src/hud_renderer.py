from functools import lru_cache
import math
import os
from typing import Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH = 1080
HEIGHT = 1920

NEON_CYAN = (0, 229, 255, 255)      # #00E5FF
NEON_RED = (255, 59, 63, 255)       # #FF3B3F
NEON_GOLD = (255, 214, 0, 255)      # #FFD600
ACTIVE_YELLOW = (255, 230, 0, 255)  # #FFE600
WHITE = (255, 255, 255, 255)
BLACK = (0, 0, 0, 255)

TITLE_Y = 175
SUBTITLE_Y = 1420
SUBTITLE_STRIP_TOP = 1270
SUBTITLE_STRIP_HEIGHT = 300

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/seguisb.ttf",
)


def resolve_accent_color(accent: str) -> tuple[int, int, int, int]:
    key = (accent or "cyan").strip().lower()
    if key in ("red", "rojo", "orange"):
        return NEON_RED
    if key in ("gold", "yellow", "amarillo", "dorado"):
        return NEON_GOLD
    return NEON_CYAN


@lru_cache(maxsize=64)
def get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    stroke_width: int = 0,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return bbox[0], bbox[1], max(bbox[2] - bbox[0], 0), max(bbox[3] - bbox[1], 0)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    words = text.strip().split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        _, _, w, _ = _measure_text(draw, candidate, font, stroke_width=stroke_width)
        if w <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _fit_wrapped_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    start_size: int,
    min_size: int,
    max_width: int,
    max_lines: int,
    stroke_width: int = 0,
) -> tuple[ImageFont.ImageFont | ImageFont.FreeTypeFont, list[str]]:
    clean = " ".join(text.strip().split())
    for size in range(start_size, min_size - 1, -2):
        font = get_font(size)
        lines = _wrap_text_to_width(draw, clean, font, max_width, stroke_width=stroke_width)
        if not lines:
            return font, []
        widest = max(_measure_text(draw, ln, font, stroke_width=stroke_width)[2] for ln in lines)
        if len(lines) <= max_lines and widest <= max_width:
            return font, lines

    font = get_font(min_size)
    lines = _wrap_text_to_width(draw, clean, font, max_width, stroke_width=stroke_width)
    return font, lines


def draw_top_title(
    overlay: Image.Image,
    title: str,
    accent_color: tuple[int, int, int, int] = NEON_CYAN,
) -> None:
    """Draw the bold top title with colored glow and heavy black outline (video_1 style)."""
    if not title or not title.strip():
        return

    draw = ImageDraw.Draw(overlay)
    stroke_w = 10
    font, lines = _fit_wrapped_text(
        draw,
        title.strip().upper(),
        start_size=62,
        min_size=38,
        max_width=WIDTH - 100,
        max_lines=2,
        stroke_width=stroke_w,
    )
    if not lines:
        return

    line_metrics = [_measure_text(draw, ln, font, stroke_width=stroke_w) for ln in lines]
    line_spacing = 10
    total_h = sum(m[3] for m in line_metrics) + line_spacing * (len(lines) - 1)
    y_cursor = TITLE_Y - total_h // 2

    for line, (bx, by, bw, bh) in zip(lines, line_metrics):
        x = (WIDTH - bw) // 2 - bx
        y = y_cursor - by
        draw.text(
            (x, y + 3),
            line,
            font=font,
            fill=(accent_color[0], accent_color[1], accent_color[2], 140),
            stroke_width=stroke_w + 4,
            stroke_fill=(accent_color[0], accent_color[1], accent_color[2], 95),
        )
        draw.text(
            (x, y),
            line,
            font=font,
            fill=WHITE,
            stroke_width=stroke_w,
            stroke_fill=BLACK,
        )
        y_cursor += bh + line_spacing


def draw_left_hud_card(
    overlay: Image.Image,
    kicker: str,
    badge: str,
    accent_color: tuple[int, int, int, int] = NEON_CYAN,
) -> None:
    """Draw the sleek top-left dual-line HUD card (kicker + main badge) from video_1.mp4."""
    badge_clean = (badge or "").strip().upper()
    kicker_clean = (kicker or "").strip().upper()
    if not badge_clean and not kicker_clean:
        return

    draw = ImageDraw.Draw(overlay)
    k_font = get_font(22)
    b_font = get_font(30)

    kw = _measure_text(draw, kicker_clean, k_font)[2] if kicker_clean else 0
    bw = _measure_text(draw, badge_clean, b_font)[2] if badge_clean else 0

    pad_x = 22
    pad_y = 14
    card_w = max(260, min(560, max(kw, bw) + pad_x * 2))
    card_h = 88 if (kicker_clean and badge_clean) else 60
    card_x = 46
    card_y = 265

    # Soft outer glow
    glow = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(glow)
    g_draw.rounded_rectangle(
        (card_x, card_y, card_x + card_w, card_y + card_h),
        radius=12,
        outline=(accent_color[0], accent_color[1], accent_color[2], 180),
        width=5,
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=5))
    overlay.alpha_composite(glow)

    draw.rounded_rectangle(
        (card_x, card_y, card_x + card_w, card_y + card_h),
        radius=12,
        fill=(10, 14, 22, 195),
        outline=accent_color,
        width=3,
    )

    if kicker_clean and badge_clean:
        draw.text((card_x + pad_x, card_y + pad_y), kicker_clean, font=k_font, fill=accent_color)
        draw.text((card_x + pad_x, card_y + pad_y + 28), badge_clean, font=b_font, fill=WHITE)
    else:
        only = badge_clean or kicker_clean
        draw.text((card_x + pad_x, card_y + 15), only, font=b_font, fill=WHITE)


def draw_pointer_callout(
    overlay: Image.Image,
    label: str,
    focus_xy: tuple[int, int],
    accent_color: tuple[int, int, int, int] = NEON_GOLD,
) -> None:
    """Draw the floating detail box + diagonal vector arrow pointing to focus_xy."""
    clean = (label or "").strip().upper()
    if not clean:
        return

    draw = ImageDraw.Draw(overlay)
    font = get_font(24)
    _, _, tw, th = _measure_text(draw, clean, font)
    pad_x = 18
    pad_y = 12
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2

    fx = max(200, min(WIDTH - 200, int(focus_xy[0])))
    fy = max(520, min(1180, int(focus_xy[1])))

    # Place box to the upper-right of the focus ring
    box_x = min(WIDTH - 45 - box_w, fx + 95)
    box_y = max(360, fy - 165)

    start_xy = (box_x + box_w // 2, box_y + box_h)
    end_xy = (fx + 18, fy - 18)

    draw.rounded_rectangle(
        (box_x, box_y, box_x + box_w, box_y + box_h),
        radius=10,
        fill=(10, 14, 22, 215),
        outline=accent_color,
        width=3,
    )
    draw.text((box_x + pad_x, box_y + pad_y - 2), clean, font=font, fill=WHITE)

    # Diagonal arrow
    draw.line([start_xy, end_xy], fill=accent_color, width=5)
    dx = end_xy[0] - start_xy[0]
    dy = end_xy[1] - start_xy[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    head_len = 20.0
    head_w = 10.0
    left_pt = (end_xy[0] - ux * head_len + px * head_w, end_xy[1] - uy * head_len + py * head_w)
    right_pt = (end_xy[0] - ux * head_len - px * head_w, end_xy[1] - uy * head_len - py * head_w)
    draw.polygon([end_xy, left_pt, right_pt], fill=accent_color)


def build_static_hud_overlay(
    title: str,
    kicker: str,
    badge: str,
    pointer_label: str = "",
    focus_xy: tuple[int, int] = (540, 920),
    accent: str = "cyan",
) -> Image.Image:
    """Pre-render static HUD elements per scene."""
    accent_color = resolve_accent_color(accent)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw_top_title(overlay, title, accent_color=accent_color)
    draw_left_hud_card(overlay, kicker, badge, accent_color=accent_color)
    if pointer_label:
        draw_pointer_callout(overlay, pointer_label, focus_xy, accent_color=accent_color)
    return overlay


def render_animated_fx_layer(
    t: float,
    focus_xy: tuple[int, int],
    accent: str = "cyan",
    particles_mode: str = "none",
    show_focus_ring: bool = True,
) -> Image.Image:
    """
    Render per-frame animated HUD pulse ring + floating technical particles
    (swirl / rise / sparks) matching video_1.mp4.
    """
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    accent_color = resolve_accent_color(accent)

    # 1. Pulsing target ring on critical mechanism point
    if show_focus_ring:
        fx = max(160, min(WIDTH - 160, int(focus_xy[0])))
        fy = max(460, min(1220, int(focus_xy[1])))
        pulse = 0.5 + 0.5 * math.sin(t * 7.5)
        r_inner = int(28 + 6 * pulse)
        r_outer = int(42 + 16 * pulse)
        alpha_outer = int(160 * (1.0 - pulse))

        draw.ellipse(
            (fx - r_outer, fy - r_outer, fx + r_outer, fy + r_outer),
            outline=(accent_color[0], accent_color[1], accent_color[2], alpha_outer),
            width=4,
        )
        draw.ellipse(
            (fx - r_inner, fy - r_inner, fx + r_inner, fy + r_inner),
            outline=accent_color,
            width=4,
        )

    # 2. Animated particle trajectories (pressure bubbles, rising flow, or sparks)
    mode = (particles_mode or "none").strip().lower()
    if mode != "none":
        num_particles = 18
        for i in range(num_particles):
            phase = (t * 0.85 + i / num_particles) % 1.0
            if mode == "rise":
                px = int(540 + 190 * math.sin(i * 1.7 + t * 2.2))
                py = int(1240 - phase * 760)
                color = NEON_CYAN if i % 3 != 0 else WHITE
            elif mode == "sparks":
                angle = (i * 2.399) + t * 1.8
                dist = 40 + phase * 260
                px = int(focus_xy[0] + math.cos(angle) * dist)
                py = int(focus_xy[1] + math.sin(angle) * dist)
                color = NEON_GOLD if i % 2 == 0 else WHITE
            else:  # swirl
                angle = t * 2.4 + i * (2 * math.pi / num_particles)
                rx = 150 + 75 * math.sin(i * 1.3 + t)
                ry = 220 + 90 * math.cos(i * 0.9 + t)
                px = int(540 + math.cos(angle) * rx)
                py = int(880 + math.sin(angle) * ry)
                color = NEON_GOLD if i % 3 == 0 else NEON_CYAN

            radius = 4 if i % 2 == 0 else 6
            alpha = int(220 * math.sin(phase * math.pi))
            if alpha > 10:
                draw.ellipse(
                    (px - radius, py - radius, px + radius, py + radius),
                    fill=(color[0], color[1], color[2], alpha),
                )

    return layer


def group_word_chunks(
    word_timings: list[dict],
    max_words_per_chunk: int = 3,
    max_width: int = 900,
    font_size: int = 60,
) -> list[list[dict]]:
    if not word_timings:
        return []

    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    font = get_font(font_size)

    chunks: list[list[dict]] = []
    current: list[dict] = []

    for item in word_timings:
        word = item["word"].strip()
        if not word:
            continue
        candidate_words = [w["word"] for w in current] + [word]
        candidate_str = " ".join(candidate_words)
        _, _, w, _ = _measure_text(draw, candidate_str, font, stroke_width=9)

        if current and (len(current) >= max_words_per_chunk or w > max_width):
            chunks.append(current)
            current = [item]
        else:
            current.append(item)

    if current:
        chunks.append(current)

    return chunks


def render_subtitle_strip(
    chunks: list[list[dict]],
    t: float,
    font_size: int = 60,
) -> Optional[Image.Image]:
    if not chunks:
        return None

    active_chunk: Optional[list[dict]] = None
    active_idx: int = -1

    for chunk in chunks:
        c_start = chunk[0]["start"]
        c_end = chunk[-1]["end"]
        if c_start - 0.05 <= t <= c_end + 0.18:
            active_chunk = chunk
            break

    if active_chunk is None:
        if t < chunks[0][0]["start"]:
            active_chunk = chunks[0]
        else:
            return None

    for idx, word_info in enumerate(active_chunk):
        if word_info["start"] - 0.03 <= t <= word_info["end"] + 0.06:
            active_idx = idx
            break
    if active_idx == -1 and t >= active_chunk[-1]["end"]:
        active_idx = len(active_chunk) - 1

    strip = Image.new("RGBA", (WIDTH, SUBTITLE_STRIP_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    font = get_font(font_size)
    stroke_w = 9
    space_w = _measure_text(draw, " ", font, stroke_width=0)[2] or 16

    words_upper = [w["word"].upper() for w in active_chunk]
    metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
    total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)

    if total_w > WIDTH - 90:
        ratio = (WIDTH - 90) / total_w
        font = get_font(max(34, int(font_size * ratio)))
        space_w = _measure_text(draw, " ", font, stroke_width=0)[2] or 12
        metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
        total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)

    center_y_local = SUBTITLE_Y - SUBTITLE_STRIP_TOP
    x_cursor = (WIDTH - total_w) // 2

    for idx, (word_str, word_info, (bx, by, bw, bh)) in enumerate(zip(words_upper, active_chunk, metrics)):
        is_active = idx == active_idx
        if is_active:
            dt = max(0.0, t - word_info["start"])
            pop_duration = 0.12
            if dt < pop_duration:
                pop_scale = 1.08 + 0.16 * math.sin((dt / pop_duration) * math.pi)
            else:
                pop_scale = 1.08

            pad = 24
            sprite_w = bw + pad * 2
            sprite_h = bh + pad * 2
            sprite = Image.new("RGBA", (sprite_w, sprite_h), (0, 0, 0, 0))
            s_draw = ImageDraw.Draw(sprite)
            s_draw.text(
                (pad - bx, pad - by),
                word_str,
                font=font,
                fill=ACTIVE_YELLOW,
                stroke_width=stroke_w,
                stroke_fill=BLACK,
            )
            scaled_w = max(1, int(round(sprite_w * pop_scale)))
            scaled_h = max(1, int(round(sprite_h * pop_scale)))
            scaled_sprite = sprite.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

            slot_cx = x_cursor + bw // 2
            paste_x = slot_cx - scaled_w // 2
            paste_y = center_y_local - scaled_h // 2
            strip.alpha_composite(scaled_sprite, dest=(paste_x, paste_y))
        else:
            draw.text(
                (x_cursor - bx, center_y_local - bh // 2 - by),
                word_str,
                font=font,
                fill=WHITE,
                stroke_width=stroke_w,
                stroke_fill=BLACK,
            )

        x_cursor += bw + space_w

    return strip
