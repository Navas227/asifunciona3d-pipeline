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
SUBTITLE_Y = 1350
SUBTITLE_STRIP_TOP = 1200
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
    """Pre-render crisp title sprite centered strictly within safe margins."""
    if not title or not title.strip():
        return None

    accent_color = resolve_accent_color(accent)
    sprite = Image.new("RGBA", (WIDTH, 320), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sprite)
    stroke_w = 10

    font, lines = _fit_wrapped_text(
        draw,
        title.strip().upper(),
        start_size=58,
        min_size=36,
        max_width=WIDTH - 140,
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
        x = max(70, (WIDTH - bw) // 2 - bx)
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
    """Pre-render the left HUD card sprite clamped strictly inside screen safe area."""
    badge_clean = (badge or "").strip().upper()
    kicker_clean = (kicker or "").strip().upper()
    if not badge_clean and not kicker_clean:
        return None

    accent_color = resolve_accent_color(accent)
    dummy = Image.new("RGBA", (10, 10))
    m_draw = ImageDraw.Draw(dummy)
    k_font = get_font(21)
    b_font = get_font(28)

    kw = _measure_text(m_draw, kicker_clean, k_font)[2] if kicker_clean else 0
    bw = _measure_text(m_draw, badge_clean, b_font)[2] if badge_clean else 0

    pad_x = 22
    pad_y = 14
    card_w = max(260, min(540, max(kw, bw) + pad_x * 2 + 18))
    card_h = 88 if (kicker_clean and badge_clean) else 60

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
        fill=(10, 14, 22, 210),
        outline=accent_color,
        width=3,
    )

    draw.rounded_rectangle(
        (margin + 10, margin + 12, margin + 16, margin + card_h - 12),
        radius=3,
        fill=accent_color,
    )

    text_x = margin + 26
    max_txt_w = card_w - 42
    if kicker_clean and badge_clean:
        while _measure_text(draw, kicker_clean, k_font)[2] > max_txt_w and k_font.size > 15:
            k_font = get_font(k_font.size - 1)
        while _measure_text(draw, badge_clean, b_font)[2] > max_txt_w and b_font.size > 18:
            b_font = get_font(b_font.size - 1)
        draw.text((text_x, margin + pad_y), kicker_clean, font=k_font, fill=accent_color)
        draw.text((text_x, margin + pad_y + 28), badge_clean, font=b_font, fill=WHITE)
    else:
        only = badge_clean or kicker_clean
        while _measure_text(draw, only, b_font)[2] > max_txt_w and b_font.size > 18:
            b_font = get_font(b_font.size - 1)
        draw.text((text_x, margin + 16), only, font=b_font, fill=WHITE)

    return sprite


def _paste_sprite_with_alpha(
    canvas: Image.Image,
    sprite: Image.Image,
    dest: tuple[int, int],
    alpha: float,
) -> None:
    if alpha <= 0.01:
        return
    if alpha >= 0.99:
        canvas.alpha_composite(sprite, dest=dest)
        return
    faded = sprite.copy()
    a_band = faded.getchannel("A").point(lambda a: int(a * alpha))
    faded.putalpha(a_band)
    canvas.alpha_composite(faded, dest=dest)


def _draw_animated_pointer(
    overlay: Image.Image,
    label: str,
    focus_xy: tuple[int, int],
    t: float,
    accent_color: tuple[int, int, int, int],
) -> None:
    """Draw callout box clamped strictly inside [60, WIDTH-60] and vector arrow to focus_xy."""
    clean = " ".join((label or "").strip().upper().split())
    if not clean or t < 0.14:
        return

    box_prog = ease_out_back((t - 0.14) / 0.24)
    arrow_prog = ease_out_cubic((t - 0.28) / 0.32)

    draw = ImageDraw.Draw(overlay)
    font = get_font(22)
    _, _, tw, th = _measure_text(draw, clean, font)
    pad_x = 16
    pad_y = 10
    box_w = min(420, tw + pad_x * 2)
    box_h = th + pad_y * 2

    fx = max(240, min(WIDTH - 240, int(focus_xy[0])))
    fy = max(540, min(1140, int(focus_xy[1])))

    # Place callout on the side with more room, strictly inside safe margins [65, WIDTH - 65]
    if fx <= WIDTH // 2:
        raw_box_x = fx + 85
    else:
        raw_box_x = fx - 85 - box_w

    box_x = max(65, min(WIDTH - 65 - box_w, raw_box_x))
    box_y = int(max(395, min(1120 - box_h, fy - 155)) - (1.0 - box_prog) * 20)
    alpha = int(255 * min(1.0, (t - 0.14) / 0.18))

    draw.rounded_rectangle(
        (box_x, box_y, box_x + box_w, box_y + box_h),
        radius=10,
        fill=(10, 14, 22, int(225 * (alpha / 255.0))),
        outline=(accent_color[0], accent_color[1], accent_color[2], alpha),
        width=3,
    )
    draw.text(
        (box_x + pad_x, box_y + pad_y - 2),
        clean,
        font=font,
        fill=(255, 255, 255, alpha),
    )

    if arrow_prog > 0.02:
        start_x = box_x + box_w // 2
        start_y = box_y + box_h if (box_y + box_h) < fy else box_y
        start_xy = (start_x, start_y)
        target_xy = (fx, fy)
        cur_x = start_xy[0] + (target_xy[0] - start_xy[0]) * arrow_prog
        cur_y = start_xy[1] + (target_xy[1] - start_xy[1]) * arrow_prog
        cur_end = (cur_x, cur_y)

        draw.line([start_xy, cur_end], fill=accent_color, width=5)

        if arrow_prog > 0.35:
            dx = target_xy[0] - start_xy[0]
            dy = target_xy[1] - start_xy[1]
            length = math.hypot(dx, dy) or 1.0
            ux, uy = dx / length, dy / length
            px, py = -uy, ux
            head_len = 18.0
            head_w = 9.0
            left_pt = (cur_x - ux * head_len + px * head_w, cur_y - uy * head_len + py * head_w)
            right_pt = (cur_x - ux * head_len - px * head_w, cur_y - uy * head_len - py * head_w)
            draw.polygon([cur_end, left_pt, right_pt], fill=accent_color)


def render_animated_hud_and_fx(
    t: float,
    dur: float,
    title: str,
    kicker: str,
    badge: str,
    pointer_label: str = "",
    focus_xy: tuple[int, int] = (540, 920),
    accent: str = "cyan",
    particles_mode: str = "none",
    show_focus_ring: bool = True,
) -> Image.Image:
    """
    Render per-frame animated HUD + motion particles + clean precision target point
    strictly inside vertical safe boundaries.
    """
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    accent_color = resolve_accent_color(accent)

    exit_alpha = 1.0
    if dur > 0.5 and t > dur - 0.18:
        exit_alpha = max(0.0, (dur - t) / 0.18)

    # 1. Animated Title (centered safely inside top margin)
    title_sprite = build_title_sprite(title, accent=accent)
    if title_sprite is not None:
        t_prog = ease_out_cubic(t / 0.28)
        ty = int((TITLE_Y - 160) - (1.0 - t_prog) * 28)
        _paste_sprite_with_alpha(layer, title_sprite, (0, ty), t_prog * exit_alpha)

    # 2. Animated Left HUD Card
    card_sprite = build_card_sprite(kicker, badge, accent=accent)
    if card_sprite is not None and t >= 0.06:
        c_prog = ease_out_back((t - 0.06) / 0.34)
        cx = int(44 - (1.0 - c_prog) * 240)
        c_alpha = min(1.0, (t - 0.06) / 0.20) * exit_alpha
        _paste_sprite_with_alpha(layer, card_sprite, (cx, 250), c_alpha)

    # 3. Animated Pointer Callout + Vector Arrow
    if pointer_label:
        _draw_animated_pointer(layer, pointer_label, focus_xy, t, accent_color)

    # 4. Precision Target Dot + Tactical Crosshair Ticks (no giant white rings)
    if show_focus_ring and t >= 0.12:
        ring_in = ease_out_back((t - 0.12) / 0.26)
        fx = max(220, min(WIDTH - 220, int(focus_xy[0])))
        fy = max(520, min(1160, int(focus_xy[1])))

        alpha_inner = int(245 * exit_alpha)
        r_dot = max(4, int(7 * ring_in))
        r_tick_in = int(16 * ring_in)
        r_tick_out = int(28 * ring_in)

        if alpha_inner > 10:
            draw.ellipse(
                (fx - r_dot, fy - r_dot, fx + r_dot, fy + r_dot),
                fill=(accent_color[0], accent_color[1], accent_color[2], alpha_inner),
                outline=(255, 255, 255, alpha_inner),
                width=2,
            )
            for k in range(4):
                ang = t * 1.8 + k * (math.pi / 2.0)
                x1 = fx + math.cos(ang) * r_tick_in
                y1 = fy + math.sin(ang) * r_tick_in
                x2 = fx + math.cos(ang) * r_tick_out
                y2 = fy + math.sin(ang) * r_tick_out
                draw.line(
                    [(x1, y1), (x2, y2)],
                    fill=(accent_color[0], accent_color[1], accent_color[2], alpha_inner),
                    width=3,
                )

    # 5. Particle System with Motion Trails
    mode = (particles_mode or "none").strip().lower()
    if mode != "none":
        num_particles = 20
        for i in range(num_particles):
            speed = 0.78 + (i % 4) * 0.14
            phase = (t * speed + i / num_particles) % 1.0
            prev_phase = max(0.0, phase - 0.035)

            def _pos_at(ph: float) -> tuple[float, float]:
                if mode == "rise":
                    px = 540.0 + 175.0 * math.sin(i * 1.7 + ph * 6.5)
                    py = 1180.0 - ph * 700.0
                    return px, py
                if mode == "sparks":
                    ang = (i * 2.39996) + ph * 2.1
                    dist = 24.0 + ph * 250.0
                    return focus_xy[0] + math.cos(ang) * dist, focus_xy[1] + math.sin(ang) * dist
                ang = ph * 2.0 * math.pi + i * (2.0 * math.pi / num_particles)
                rx = 140.0 + 75.0 * math.sin(i * 1.3 + ph * 4.0)
                ry = 200.0 + 85.0 * math.cos(i * 0.9 + ph * 4.0)
                return 540.0 + math.cos(ang) * rx, 860.0 + math.sin(ang) * ry

            x_now, y_now = _pos_at(phase)
            x_prev, y_prev = _pos_at(prev_phase)

            if mode == "rise":
                color = NEON_CYAN if i % 3 != 0 else WHITE
            elif mode == "sparks":
                color = NEON_GOLD if i % 2 == 0 else NEON_RED
            else:
                color = NEON_GOLD if i % 3 == 0 else NEON_CYAN

            alpha = int(215 * math.sin(phase * math.pi) * exit_alpha)
            if alpha > 12:
                radius = 3 + (i % 3)
                draw.line(
                    [(x_prev, y_prev), (x_now, y_now)],
                    fill=(color[0], color[1], color[2], alpha // 2),
                    width=max(2, radius),
                )
                draw.ellipse(
                    (x_now - radius, y_now - radius, x_now + radius, y_now + radius),
                    fill=(color[0], color[1], color[2], alpha),
                )

    return layer


def group_word_chunks(
    word_timings: list[dict],
    max_words_per_chunk: int = 2,
    max_width: int = 860,
    font_size: int = 66,
) -> list[list[dict]]:
    if not word_timings:
        return []

    dummy = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(dummy)
    font = get_font(font_size)

    chunks: list[list[dict]] = []
    current: list[dict] = []

    for item in word_timings:
        word = " ".join(str(item["word"]).strip().split())
        if not word:
            continue
        clean_item = {**item, "word": word}
        candidate_words = [w["word"] for w in current] + [word]
        candidate_str = " ".join(candidate_words)
        _, _, w, _ = _measure_text(draw, candidate_str, font, stroke_width=8)

        if current and (len(current) >= max_words_per_chunk or w > max_width):
            chunks.append(current)
            current = [clean_item]
        else:
            current.append(clean_item)

    if current:
        chunks.append(current)

    return chunks


def render_subtitle_strip(
    chunks: list[list[dict]],
    t: float,
    font_size: int = 66,
) -> Optional[Image.Image]:
    if not chunks:
        return None

    active_chunk: Optional[list[dict]] = None
    active_idx: int = -1

    for idx_c, chunk in enumerate(chunks):
        c_start = chunk[0]["start"]
        next_start = chunks[idx_c + 1][0]["start"] if idx_c + 1 < len(chunks) else chunk[-1]["end"] + 0.15
        if c_start - 0.02 <= t < next_start:
            active_chunk = chunk
            break

    if active_chunk is None:
        if t < chunks[0][0]["start"]:
            active_chunk = chunks[0]
        else:
            return None

    for idx, word_info in enumerate(active_chunk):
        if word_info["start"] - 0.02 <= t <= word_info["end"] + 0.04:
            active_idx = idx
            break
    if active_idx == -1:
        active_idx = 0 if t < active_chunk[0]["start"] else len(active_chunk) - 1

    strip = Image.new("RGBA", (WIDTH, SUBTITLE_STRIP_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(strip)
    font = get_font(font_size)
    stroke_w = 8
    space_w = max(20, _measure_text(draw, " ", font, stroke_width=0)[2])

    words_upper = [w["word"].upper() for w in active_chunk]
    metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
    total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)
    max_h = max((m[3] for m in metrics), default=60)

    if total_w > WIDTH - 140:
        ratio = (WIDTH - 140) / total_w
        font = get_font(max(38, int(font_size * ratio)))
        space_w = max(16, _measure_text(draw, " ", font, stroke_width=0)[2])
        metrics = [_measure_text(draw, word, font, stroke_width=stroke_w) for word in words_upper]
        total_w = sum(m[2] for m in metrics) + space_w * max(len(metrics) - 1, 0)
        max_h = max((m[3] for m in metrics), default=50)

    center_y_local = SUBTITLE_Y - SUBTITLE_STRIP_TOP
    x_cursor = max(70, (WIDTH - total_w) // 2)

    pill_pad_x = 28
    pill_pad_y = 18
    pill_left = max(42, x_cursor - pill_pad_x)
    pill_right = min(WIDTH - 42, x_cursor + total_w + pill_pad_x)
    draw.rounded_rectangle(
        (
            pill_left,
            center_y_local - max_h // 2 - pill_pad_y,
            pill_right,
            center_y_local + max_h // 2 + pill_pad_y,
        ),
        radius=22,
        fill=(8, 10, 16, 195),
        outline=(255, 255, 255, 50),
        width=2,
    )

    for idx, (word_str, word_info, (bx, by, bw, bh)) in enumerate(zip(words_upper, active_chunk, metrics)):
        is_active = idx == active_idx
        if is_active:
            dt = max(0.0, t - word_info["start"])
            pop_duration = 0.11
            if dt < pop_duration:
                pop_scale = 1.08 + 0.14 * math.sin((dt / pop_duration) * math.pi)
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
