from functools import lru_cache
import math
import os
from typing import Optional

from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH = 1080
HEIGHT = 1920

NEON_CYAN = (0, 229, 255, 255)      # #00E5FF
NEON_ORANGE = (255, 109, 0, 255)    # #FF6D00
ACTIVE_YELLOW = (255, 230, 0, 255)  # #FFE600
WHITE = (255, 255, 255, 255)
BLACK = (0, 0, 0, 255)

TITLE_Y = 175
SUBTITLE_Y = 1400
SUBTITLE_STRIP_TOP = 1240
SUBTITLE_STRIP_HEIGHT = 320  # Covers y=[1240, 1560], centered around y=1400

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/seguisb.ttf",
    "C:/Windows/Fonts/impact.ttf",
)


@lru_cache(maxsize=64)
def get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a bold TrueType font with Linux/Windows fallbacks."""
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
    """Return (left, top, width, height) using textbbox."""
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return bbox[0], bbox[1], max(bbox[2] - bbox[0], 0), max(bbox[3] - bbox[1], 0)


def _wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    """Wrap text into lines that fit inside max_width according to textbbox."""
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
    """Shrink font size until wrapped text fits within max_width and max_lines."""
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


def draw_top_title(overlay: Image.Image, title: str, accent_color: tuple[int, int, int, int] = NEON_CYAN) -> None:
    """Draw the top title centered around y=175 with a thick black outline."""
    if not title or not title.strip():
        return

    draw = ImageDraw.Draw(overlay)
    stroke_w = 10
    font, lines = _fit_wrapped_text(
        draw,
        title.strip().upper(),
        start_size=64,
        min_size=36,
        max_width=WIDTH - 110,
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
        # Subtle cyan/orange glow shadow behind stroke
        draw.text(
            (x, y + 3),
            line,
            font=font,
            fill=(accent_color[0], accent_color[1], accent_color[2], 95),
            stroke_width=stroke_w + 3,
            stroke_fill=(0, 0, 0, 200),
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


def draw_neon_arrow(
    overlay: Image.Image,
    start_xy: tuple[int, int],
    elbow_xy: tuple[int, int],
    target_xy: tuple[int, int],
    color: tuple[int, int, int, int] = NEON_CYAN,
) -> None:
    """Draw a glowing neon vector elbow arrow from HUD card toward a target point."""
    glow_layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow_layer)

    points = [start_xy, elbow_xy, target_xy]
    glow_color = (color[0], color[1], color[2], 190)
    glow_draw.line(points, fill=glow_color, width=10, joint="curve")
    glow_draw.ellipse(
        (target_xy[0] - 12, target_xy[1] - 12, target_xy[0] + 12, target_xy[1] + 12),
        fill=glow_color,
    )
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=7))
    overlay.alpha_composite(glow_layer)

    sharp_draw = ImageDraw.Draw(overlay)
    sharp_draw.line(points, fill=color, width=4, joint="curve")

    # Start anchor dot
    sharp_draw.ellipse(
        (start_xy[0] - 6, start_xy[1] - 6, start_xy[0] + 6, start_xy[1] + 6),
        fill=WHITE,
        outline=color,
        width=2,
    )

    # Vector arrowhead pointing into target_xy
    dx = target_xy[0] - elbow_xy[0]
    dy = target_xy[1] - elbow_xy[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux  # perpendicular

    head_len = 22.0
    head_half_w = 10.0
    tip = target_xy
    left_pt = (
        tip[0] - ux * head_len + px * head_half_w,
        tip[1] - uy * head_len + py * head_half_w,
    )
    right_pt = (
        tip[0] - ux * head_len - px * head_half_w,
        tip[1] - uy * head_len - py * head_half_w,
    )
    sharp_draw.polygon([tip, left_pt, right_pt], fill=color)
    sharp_draw.ellipse(
        (target_xy[0] - 5, target_xy[1] - 5, target_xy[0] + 5, target_xy[1] + 5),
        fill=WHITE,
    )


def draw_hud_card_and_arrow(
    overlay: Image.Image,
    badge_text: str,
    scene_index: int = 0,
    accent_color: Optional[tuple[int, int, int, int]] = None,
) -> None:
    """
    Draw an auto-sizing HUD badge card measured with textbbox so text never clips,
    paired with a neon vector arrow pointing toward the 3D subject.
    """
    if not badge_text or not badge_text.strip():
        return

    if accent_color is None:
        accent_color = NEON_CYAN if scene_index % 2 == 0 else NEON_ORANGE

    measure_draw = ImageDraw.Draw(overlay)
    pad_x = 28
    pad_y = 20
    dot_space = 26
    max_card_w = 880
    max_text_w = max_card_w - pad_x * 2 - dot_space

    font, lines = _fit_wrapped_text(
        measure_draw,
        badge_text.strip().upper(),
        start_size=34,
        min_size=22,
        max_width=max_text_w,
        max_lines=3,
        stroke_width=0,
    )
    if not lines:
        return

    metrics = [_measure_text(measure_draw, ln, font) for ln in lines]
    text_block_w = max(m[2] for m in metrics)
    line_gap = 8
    text_block_h = sum(m[3] for m in metrics) + line_gap * (len(lines) - 1)

    card_w = max(200, min(max_card_w, text_block_w + pad_x * 2 + dot_space))
    card_h = max(72, text_block_h + pad_y * 2)

    # Alternate card placement cleanly between left, center, and right below title
    lane = scene_index % 3
    if lane == 0:
        card_x = 70
        target_xy = (510, 790)
    elif lane == 1:
        card_x = max(70, WIDTH - 70 - card_w)
        target_xy = (570, 820)
    else:
        card_x = (WIDTH - card_w) // 2
        target_xy = (540, 770)

    card_y = 320

    # Neon arrow from card bottom edge toward center mechanism
    start_xy = (card_x + card_w // 2, card_y + card_h)
    elbow_y = card_y + card_h + 95
    elbow_xy = (start_xy[0], elbow_y)
    draw_neon_arrow(overlay, start_xy, elbow_xy, target_xy, color=accent_color)

    # Glow behind HUD card border
    card_glow = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    cg_draw = ImageDraw.Draw(card_glow)
    cg_draw.rounded_rectangle(
        (card_x, card_y, card_x + card_w, card_y + card_h),
        radius=14,
        outline=(accent_color[0], accent_color[1], accent_color[2], 150),
        width=6,
    )
    card_glow = card_glow.filter(ImageFilter.GaussianBlur(radius=6))
    overlay.alpha_composite(card_glow)

    draw = ImageDraw.Draw(overlay)
    # Translucent dark HUD background
    draw.rounded_rectangle(
        (card_x, card_y, card_x + card_w, card_y + card_h),
        radius=14,
        fill=(8, 16, 28, 212),
        outline=accent_color,
        width=3,
    )

    # Corner tech brackets
    bracket = 14
    for cx, cy, sx, sy in (
        (card_x - 3, card_y - 3, 1, 1),
        (card_x + card_w + 3, card_y - 3, -1, 1),
        (card_x - 3, card_y + card_h + 3, 1, -1),
        (card_x + card_w + 3, card_y + card_h + 3, -1, -1),
    ):
        draw.line([(cx, cy), (cx + sx * bracket, cy)], fill=WHITE, width=3)
        draw.line([(cx, cy), (cx, cy + sy * bracket)], fill=WHITE, width=3)

    # Status pulse dot
    dot_cx = card_x + pad_x + 6
    dot_cy = card_y + card_h // 2
    draw.ellipse((dot_cx - 7, dot_cy - 7, dot_cx + 7, dot_cy + 7), fill=accent_color)

    # Centered wrapped badge text inside measured card bounds
    text_x_base = card_x + pad_x + dot_space
    y_cursor = card_y + (card_h - text_block_h) // 2
    for line, (bx, by, _, bh) in zip(lines, metrics):
        draw.text(
            (text_x_base - bx, y_cursor - by),
            line,
            font=font,
            fill=WHITE,
        )
        y_cursor += bh + line_gap


def build_static_hud_overlay(
    title: str,
    badge: str,
    scene_index: int = 0,
    accent_color: Optional[tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Pre-render the static per-scene HUD overlay (title, auto-sized card, neon arrow)."""
    if accent_color is None:
        accent_color = NEON_CYAN if scene_index % 2 == 0 else NEON_ORANGE

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw_top_title(overlay, title, accent_color=accent_color)
    draw_hud_card_and_arrow(overlay, badge, scene_index=scene_index, accent_color=accent_color)
    return overlay


def group_word_chunks(
    word_timings: list[dict],
    max_words_per_chunk: int = 4,
    max_width: int = 900,
    font_size: int = 58,
) -> list[list[dict]]:
    """Split word timing entries into visual subtitle chunks that fit inside max_width."""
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
        _, _, w, _ = _measure_text(draw, candidate_str, font, stroke_width=8)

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
    font_size: int = 58,
) -> Optional[Image.Image]:
    """
    Render dynamic subtitles centered around y=1400 on a 1080x320 RGBA strip.
    Active word gets a smooth scale-pop effect and yellow (#FFE600) highlight.
    Returns None if no chunk is active at time t.
    """
    if not chunks:
        return None

    active_chunk: Optional[list[dict]] = None
    active_idx: int = -1

    for chunk in chunks:
        c_start = chunk[0]["start"]
        c_end = chunk[-1]["end"]
        if c_start - 0.05 <= t <= c_end + 0.20:
            active_chunk = chunk
            break

    if active_chunk is None:
        # Hold first chunk briefly at scene start or last chunk until scene margin ends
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
    stroke_w = 8
    space_w = _measure_text(draw, " ", font, stroke_width=0)[2] or 16

    words_upper = [w["word"].upper() for w in active_chunk]
    metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
    total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)

    # Scale down font cleanly if a chunk happens to exceed safe width
    if total_w > WIDTH - 90:
        ratio = (WIDTH - 90) / total_w
        font = get_font(max(32, int(font_size * ratio)))
        space_w = _measure_text(draw, " ", font, stroke_width=0)[2] or 12
        metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
        total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)

    center_y_local = SUBTITLE_Y - SUBTITLE_STRIP_TOP
    x_cursor = (WIDTH - total_w) // 2

    for idx, (word_str, word_info, (bx, by, bw, bh)) in enumerate(zip(words_upper, active_chunk, metrics)):
        is_active = idx == active_idx
        if is_active:
            dt = max(0.0, t - word_info["start"])
            pop_duration = 0.14
            if dt < pop_duration:
                pop_scale = 1.08 + 0.16 * math.sin((dt / pop_duration) * math.pi)
            else:
                pop_scale = 1.08

            # Render active word on a padded sprite and resample for smooth scale pop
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


def render_hud_frame(
    base_rgb: Image.Image,
    title: str,
    badge: str,
    chunks: list[list[dict]],
    t: float,
    scene_index: int = 0,
) -> Image.Image:
    """Convenience helper to render full HUD + dynamic subtitles onto a 1080x1920 image."""
    frame = base_rgb.convert("RGBA")
    static_overlay = build_static_hud_overlay(title, badge, scene_index=scene_index)
    frame.alpha_composite(static_overlay)
    sub_strip = render_subtitle_strip(chunks, t)
    if sub_strip is not None:
        frame.alpha_composite(sub_strip, dest=(0, SUBTITLE_STRIP_TOP))
    return frame.convert("RGB")
