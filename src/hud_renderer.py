from functools import lru_cache
import math
import os
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1080
HEIGHT = 1920

ACTIVE_YELLOW = (255, 230, 0, 255)  # #FFE600
WHITE = (255, 255, 255, 255)
BLACK = (12, 14, 18, 255)

SUBTITLE_Y = 1460
SUBTITLE_STRIP_TOP = 1310
SUBTITLE_STRIP_HEIGHT = 300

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


def draw_clean_callout(
    overlay: Image.Image,
    label_text: str,
    target_xy: tuple[int, int],
) -> None:
    """
    Draw a clean comic/technical white speech-bubble callout with thick black outline
    and triangular pointer aimed directly at target_xy.
    """
    if not label_text or not label_text.strip():
        return

    draw = ImageDraw.Draw(overlay)
    pad_x = 26
    pad_y = 18
    max_box_w = 540

    font, lines = _fit_wrapped_text(
        draw,
        label_text.strip().upper(),
        start_size=34,
        min_size=24,
        max_width=max_box_w - pad_x * 2,
        max_lines=2,
        stroke_width=0,
    )
    if not lines:
        return

    metrics = [_measure_text(draw, ln, font) for ln in lines]
    text_block_w = max(m[2] for m in metrics)
    line_gap = 6
    text_block_h = sum(m[3] for m in metrics) + line_gap * (len(lines) - 1)

    box_w = max(140, text_block_w + pad_x * 2)
    box_h = max(62, text_block_h + pad_y * 2)

    tx = max(180, min(WIDTH - 180, int(target_xy[0])))
    ty = max(420, min(1240, int(target_xy[1])))

    # Place callout cleanly above (or below if too high) the target point
    place_above = ty > 540
    if place_above:
        box_y = max(250, ty - 145 - box_h)
    else:
        box_y = min(1150, ty + 135)

    # Shift horizontally away from center if needed so it frames the subject cleanly
    if tx < WIDTH // 2:
        box_x = max(55, tx - box_w // 2 - 40)
    else:
        box_x = min(WIDTH - 55 - box_w, tx - box_w // 2 + 40)

    # Anchor base of triangular pointer on the closest edge of the box
    anchor_x = max(box_x + 28, min(box_x + box_w - 28, tx))
    if place_above:
        anchor_y = box_y + box_h - 2
    else:
        anchor_y = box_y + 2

    triangle = [
        (anchor_x - 16, anchor_y),
        (anchor_x + 16, anchor_y),
        (tx, ty),
    ]

    # Soft drop shadow for depth over 3D render
    shadow_offset = 6
    draw.rounded_rectangle(
        (box_x + shadow_offset, box_y + shadow_offset, box_x + box_w + shadow_offset, box_y + box_h + shadow_offset),
        radius=18,
        fill=(0, 0, 0, 140),
    )

    # Outer outline of bubble + pointer
    draw.polygon(triangle, fill=WHITE, outline=BLACK)
    draw.rounded_rectangle(
        (box_x, box_y, box_x + box_w, box_y + box_h),
        radius=18,
        fill=WHITE,
        outline=BLACK,
        width=5,
    )
    # Re-fill interior triangle slightly inside border so seam between box and pointer is seamless
    inner_y = anchor_y - 3 if place_above else anchor_y + 3
    draw.polygon(
        [(anchor_x - 12, inner_y), (anchor_x + 12, inner_y), (tx, ty)],
        fill=WHITE,
    )
    draw.line([(anchor_x - 15, anchor_y), (tx, ty)], fill=BLACK, width=5)
    draw.line([(anchor_x + 15, anchor_y), (tx, ty)], fill=BLACK, width=5)

    # Small target ring at tip
    draw.ellipse((tx - 7, ty - 7, tx + 7, ty + 7), fill=WHITE, outline=BLACK, width=4)

    # Draw crisp dark text centered inside white callout
    y_cursor = box_y + (box_h - text_block_h) // 2
    for line, (bx, by, lw, bh) in zip(lines, metrics):
        text_x = box_x + (box_w - lw) // 2 - bx
        draw.text(
            (text_x, y_cursor - by),
            line,
            font=font,
            fill=BLACK,
        )
        y_cursor += bh + line_gap


def build_static_hud_overlay(
    title: str = "",
    badge: str = "",
    scene_index: int = 0,
    callout_xy: Optional[tuple[int, int]] = None,
) -> Image.Image:
    """
    Pre-render the clean minimal callout overlay (no heavy top/bottom bars).
    Falls back to badge or title if only one is provided.
    """
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    label = (badge or "").strip()
    if not label and scene_index > 0:
        label = (title or "").strip()

    if not label:
        return overlay

    if callout_xy is None:
        default_targets = ((490, 820), (590, 860), (520, 780))
        callout_xy = default_targets[scene_index % len(default_targets)]

    draw_clean_callout(overlay, label, callout_xy)
    return overlay


def group_word_chunks(
    word_timings: list[dict],
    max_words_per_chunk: int = 3,
    max_width: int = 880,
    font_size: int = 56,
) -> list[list[dict]]:
    """Split word timing entries into short, fast-reading 2-3 word subtitle chunks."""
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
    font_size: int = 56,
) -> Optional[Image.Image]:
    """
    Render compact dynamic subtitles centered around y=1460 on a 1080x300 RGBA strip.
    """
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
    stroke_w = 8
    space_w = _measure_text(draw, " ", font, stroke_width=0)[2] or 16

    words_upper = [w["word"].upper() for w in active_chunk]
    metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
    total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)

    if total_w > WIDTH - 100:
        ratio = (WIDTH - 100) / total_w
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
            pop_duration = 0.12
            if dt < pop_duration:
                pop_scale = 1.06 + 0.14 * math.sin((dt / pop_duration) * math.pi)
            else:
                pop_scale = 1.06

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
