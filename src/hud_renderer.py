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
SUBTITLE_Y = 1430
SUBTITLE_STRIP_TOP = 1280
SUBTITLE_STRIP_HEIGHT = 300

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/seguisb.ttf",
)


def ease_out_cubic(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return 1.0 - pow(1.0 - x, 3)


def ease_out_back(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * pow(x - 1.0, 3) + c1 * pow(x - 1.0, 2)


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


@lru_cache(maxsize=32)
def build_title_sprite(title: str, accent: str = "cyan") -> Optional[Image.Image]:
    """Pre-render crisp title sprite once per scene so per-frame slide/fade is instantaneous."""
    if not title or not title.strip():
        return None

    accent_color = resolve_accent_color(accent)
    sprite = Image.new("RGBA", (WIDTH, 320), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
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
        return None

    line_metrics = [_measure_text(draw, ln, font, stroke_width=stroke_w) for ln in lines]
    line_spacing = 10
    total_h = sum(m[3] for m in line_metrics) + line_spacing * (len(lines) - 1)
    y_cursor = 160 - total_h // 2

    for line, (bx, by, bw, bh) in zip(lines, line_metrics):
        x = (WIDTH - bw) // 2 - bx
        y = y_cursor - by
        draw.text(
            (x, y + 4),
            line,
            font=font,
            fill=(accent_color[0], accent_color[1], accent_color[2], 145),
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

    return sprite


@lru_cache(maxsize=32)
def build_card_sprite(kicker: str, badge: str, accent: str = "cyan") -> Optional[Image.Image]:
    """Pre-render the left HUD card sprite with neon glow for smooth slide-in animation."""
    badge_clean = (badge or "").strip().upper()
    kicker_clean = (kicker or "").strip().upper()
    if not badge_clean and not kicker_clean:
        return None

    accent_color = resolve_accent_color(accent)
    dummy = Image.new("RGBA", (10, 10))
    m_draw = ImageDraw.Draw(dummy)
    k_font = get_font(22)
    b_font = get_font(30)

    kw = _measure_text(m_draw, kicker_clean, k_font)[2] if kicker_clean else 0
    bw = _measure_text(m_draw, badge_clean, b_font)[2] if badge_clean else 0

    pad_x = 24
    pad_y = 14
    card_w = max(270, min(580, max(kw, bw) + pad_x * 2 + 18))
    card_h = 90 if (kicker_clean and badge_clean) else 62

    margin = 16
    sprite = Image.new("RGBA", (card_w + margin * 2, card_h + margin * 2), (0, 0, 0, 0))

    glow = Image.new("RGBA", sprite.size, (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(glow)
    g_draw.rounded_rectangle(
        (margin, margin, margin + card_w, margin + card_h),
        radius=12,
        outline=(accent_color[0], accent_color[1], accent_color[2], 190),
        width=5,
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=6))
    sprite.alpha_composite(glow)

    draw = ImageDraw.Draw(sprite)
    draw.rounded_rectangle(
        (margin, margin, margin + card_w, margin + card_h),
        radius=12,
        fill=(10, 14, 22, 205),
        outline=accent_color,
        width=3,
    )

    # Vertical accent bar on left inside card
    draw.rounded_rectangle(
        (margin + 10, margin + 12, margin + 16, margin + card_h - 12),
        radius=3,
        fill=accent_color,
    )

    text_x = margin + 28
    if kicker_clean and badge_clean:
        draw.text((text_x, margin + pad_y), kicker_clean, font=k_
