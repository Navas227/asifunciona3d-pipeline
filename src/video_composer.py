import math
import os
import tempfile
from typing import Optional

from PIL import Image, ImageEnhance, ImageOps

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    VideoClip,
    concatenate_videoclips,
)
import numpy as np

from src.audio_engine import (
    SAMPLE_RATE,
    save_wav,
    synth_ambient_drone,
    synth_clack,
    synth_hiss,
    synth_whoosh,
    synthesize_narration,
)
from src.hud_renderer import (
    HEIGHT,
    SUBTITLE_STRIP_TOP,
    WIDTH,
    group_word_chunks,
    render_animated_hud_and_fx,
    render_subtitle_strip,
)

FPS = 30
LOOP_CROSSFADE_S = 0.45
LOOP_MARGIN_S = 0.15
CUT_TRANSITION_S = 0.22
HOOK_PUNCH_S = 0.36


def _resolve_image_path(
    image_ref: str,
    image_paths: Optional[dict[str, str]],
    base_dir: Optional[str],
) -> str:
    if image_paths and image_ref in image_paths:
        resolved = image_paths[image_ref]
    elif os.path.isabs(image_ref):
        resolved = image_ref
    elif base_dir:
        resolved = os.path.join(base_dir, image_ref)
    else:
        resolved = image_ref

    if not os.path.exists(resolved):
        raise FileNotFoundError(f"No se encontró la imagen de escena: '{resolved}' (ref='{image_ref}')")
    return resolved


def _load_vertical_rgb(path: str) -> Image.Image:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (WIDTH, HEIGHT):
            rgb = ImageOps.fit(rgb, (WIDTH, HEIGHT), method=Image.Resampling.LANCZOS)
        return rgb.copy()


def _camera_transform(
    img: Image.Image,
    zoom: float,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> Image.Image:
    """Apply smooth 2D camera pan + zoom clamped safely inside image boundaries."""
    z = max(float(zoom), 1.0)
    crop_w = WIDTH / z
    crop_h = HEIGHT / z

    max_pan_x = (WIDTH - crop_w) * 0.5
    max_pan_y = (HEIGHT - crop_h) * 0.5

    clamped_px = max(-max_pan_x, min(max_pan_x, pan_x))
    clamped_py = max(-max_pan_y, min(max_pan_y, pan_y))

    cx = WIDTH * 0.5 + clamped_px
    cy = HEIGHT * 0.5 + clamped_py
    extent = (
        cx - crop_w * 0.5,
        cy - crop_h * 0.5,
        cx + crop_w * 0.5,
        cy + crop_h * 0.5,
    )
    return img.transform(
        (WIDTH, HEIGHT),
        Image.Transform.EXTENT,
        data=extent,
        resample=Image.Resampling.BICUBIC,
    )


def _overlay_with_alpha(base_rgba: Image.Image, overlay_rgba: Image.Image, opacity: float) -> None:
    if opacity <= 0.01:
        return
    if opacity >= 0.99:
        base_rgba.alpha_composite(overlay_rgba)
        return
    faded = overlay_rgba.copy()
    alpha_band = faded.getchannel("A").point(lambda a: int(a * opacity))
    faded.putalpha(alpha_band)
    base_rgba.alpha_composite(faded)


def _mix_sfx_into_bed(bed: np.ndarray, sfx: np.ndarray, start_s: float, gain: float = 1.0) -> None:
    start_idx = max(0, int(round(start_s * SAMPLE_RATE)))
    if start_idx >= len(bed):
        return
    available = min(len(sfx), len(bed) - start_idx)
    if available <= 0:
        return
    bed[start_idx : start_idx + available] += sfx[:available] * gain


def _fallback_timings_from_subtitle(subtitle: str, duration: float) -> list[dict]:
    words = [w for w in subtitle.strip().split() if w]
    if not words or duration <= 0:
        return []
    usable = max(duration - LOOP_MARGIN_S, duration * 0.8)
    step = usable / len(words)
    return [
        {"word": w, "start": i * step, "end": (i + 1) * step}
        for i, w in enumerate(words)
    ]


def _resolve_motion_profile(scene: dict, idx: int) -> tuple[float, float, int, float, bool]:
    """Map semantic motion presets ('punch_in', 'shake_hit', 'zoom_out', 'pan_up') to camera params."""
    motion = str(scene.get("motion", "zoom_in")).strip().lower()
    is_punch = motion == "punch_in" or idx == 0

    shake_amp = int(scene.get("shake_amp", 0) or 0)
    shake_dur = float(scene.get("shake_dur", 0.0) or 0.0)
    if motion == "shake_hit" and shake_amp <= 0:
        shake_amp = 18
        shake_dur = 0.38

    if motion == "zoom_out":
        z0 = float(scene.get("zoom_start", 1.22))
        z1 = float(scene.get("zoom_end", 1.05))
    elif motion == "shake_hit":
        z0 = float(scene.get("zoom_start", 1.08))
        z1 = float(scene.get("zoom_end", 1.24))
    else:
        z0 = float(scene.get("zoom_start", 1.04))
        z1 = float(scene.get("zoom_end", 1.19))

    return max(1.02, z0), max(1.02, z1), shake_amp, shake_dur, is_punch


def compose_short(
    plan: dict,
    output_path: str,
    image_paths: Optional[dict[str, str]] = None,
    base_dir: Optional[str] = None,
) -> str:
    scenes = plan.get("scenes") or []
    if not scenes:
        raise ValueError("El plan no contiene escenas ('scenes').")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    loaded_images: list[Image.Image] = []
    for scene in scenes:
        img_path = _resolve_image_path(scene["image"], image_paths=image_paths, base_dir=base_dir)
        loaded_images.append(_load_vertical_rgb(img_path))

    first_image = loaded_images[0]
    first_zoom_start, _, _, _, _ = _resolve_motion_profile(scenes[0], 0)
    first_loop_target = _camera_transform(first_image, first_zoom_start)

    scene_clips: list[VideoClip] = []
    narration_clips: list[AudioFileClip] = []
    sfx_events: list[tuple[str, float, float]] = []

    with tempfile.TemporaryDirectory(prefix="temp_render_") as tmp_dir:
        current_time = 0.0

        for idx, (scene, base_img) in enumerate(zip(scenes, loaded_images)):
            is_last = idx == len(scenes) - 1
            narration_text = (scene.get("narration") or "").strip()
            subtitle_text = (scene.get("subtitle") or "").strip()

            mp3_path: Optional[str] = None
            word_timings: list[dict] = []
            tts_dur = float(scene.get("duration", 3.0))

            if narration_text:
                mp3_file = os.path.join(tmp_dir, f"narration_{idx}.mp3")
                mp3_path, word_timings, tts_dur = synthesize_narration(narration_text, mp3_file)
            elif subtitle_text:
                word_timings = _fallback_timings_from_subtitle(subtitle_text, tts_dur)

            do_loop_crossfade = bool(scene.get("loop_crossfade", False)) or is_last
            min_dur = (LOOP_CROSSFADE_S + LOOP_MARGIN_S) if do_loop_crossfade else 1.1
            scene_dur = max(tts_dur + LOOP_MARGIN_S, min_dur)

            if mp3_path:
                n_clip = AudioFileClip(mp3_path).set_start(current_time)
                narration_clips.append(n_clip)

            zoom_start, zoom_end, shake_amp, shake_dur, is_punch = _resolve_motion_profile(scene, idx)
            motion_mode = str(scene.get("motion", "zoom_in")).strip().lower()

            # Sound design cues synchronized with camera motion
            if idx == 0:
                sfx_events.append(("whoosh", 0.0, 0.65))
                sfx_events.append(("clack", 0.14, 0.58))
            else:
                sfx_events.append(("whoosh", max(0.0, current_time - 0.14), 0.54))

            if shake_amp > 0:
                sfx_events.append(("clack", current_time + 0.02, 0.80))
            elif idx > 0:
                sfx_events.append(("clack", current_time + 0.04, 0.36))

            if scene.get("particles") in ("rise", "sparks"):
                sfx_events.append(("hiss", current_time + 0.16, 0.36))

            # Clamp focus point to central mechanism zone so pointer never aims at empty borders
            raw_fx = int(scene.get("focus_x", 540))
            raw_fy = int(scene.get("focus_y", 920))
            focus_xy = (
                max(360, min(720, raw_fx)),
                max(680, min(1120, raw_fy)),
            )

            accent = scene.get("accent", "cyan")
            particles_mode = scene.get("particles", "none")
            show_ring = (idx > 0 and not is_last) or bool(scene.get("pointer_label"))

            subtitle_chunks = group_word_chunks(word_timings)

            # Camera tracks smoothly toward the mechanism's focus point (or sweeps upward on pan_up)
            target_pan_x = (focus_xy[0] - WIDTH * 0.5) * 0.42
            target_pan_y = (focus_xy[1] - HEIGHT * 0.5) * 0.42
            if motion_mode == "pan_up":
                target_pan_y -= 65.0

            def make_scene_frame_fn(
                bg_img: Image.Image = base_img,
                dur: float = scene_dur,
                z0: float = zoom_start,
                z1: float = zoom_end,
                t_px: float = target_pan_x,
                t_py: float = target_pan_y,
                s_amp: int = shake_amp,
                s_dur: float = shake_dur,
                punch_entry: bool = is_punch,
                sc_title: str = scene.get("title", ""),
                sc_kicker: str = scene.get("kicker", ""),
                sc_badge: str = scene.get("badge", ""),
                sc_pointer: str = scene.get("pointer_label", ""),
                f_xy: tuple[int, int] = focus_xy,
                acc: str = accent,
                p_mode: str = particles_mode,
                ring_on: bool = show_ring,
                chunks: list[list[dict]] = subtitle_chunks,
                loop_xfade: bool = do_loop_crossfade,
                has_entry_flash: bool = (idx > 0),
            ):
                def make_frame(t: float) -> np.ndarray:
                    progress = min(max(t / max(dur, 1e-6), 0.0), 1.0)
                    eased = progress * progress * (3.0 - 2.0 * progress)

                    # Dopamine hook punch-in (0.0s -> 0.36s) or whip-zoom cut settle
                    entry_boost = 0.0
                    if punch_entry and t < HOOK_PUNCH_S:
                        p = 1.0 - (t / HOOK_PUNCH_S)
                        entry_boost = 0.20 * (p * p * p)
                    elif has_entry_flash and t < CUT_TRANSITION_S:
                        whip_p = 1.0 - (t / CUT_TRANSITION_S)
                        entry_boost = 0.10 * (whip_p * whip_p)

                    zoom = z0 + (z1 - z0) * eased + entry_boost

                    float_x = math.sin(t * 2.1) * 4.5
                    float_y = math.cos(t * 1.7) * 4.5
                    pan_x = t_px * eased + float_x
                    pan_y = t_py * eased + float_y

                    if s_amp > 0 and s_dur > 0.0 and t < s_dur:
                        decay = (1.0 - (t / s_dur)) ** 1.5
                        pan_x += s_amp * decay * math.sin(t * 54.0)
                        pan_y += s_amp * decay * math.cos(t * 67.0)

                    frame_rgb = _camera_transform(bg_img, zoom, pan_x=pan_x, pan_y=pan_y)

                    # Brief cinematic exposure flash on scene cut
                    if has_entry_flash and t < 0.14:
                        flash_factor = 1.0 + 0.34 * (1.0 - t / 0.14)
                        frame_rgb = ImageEnhance.Brightness(frame_rgb).enhance(flash_factor)

                    hud_opacity = 1.0
                    if loop_xfade and dur > LOOP_CROSSFADE_S:
                        xfade_start = dur - LOOP_CROSSFADE_S
                        if t >= xfade_start:
                            alpha = min(max((t - xfade_start) / LOOP_CROSSFADE_S, 0.0), 1.0)
                            frame_rgb = Image.blend(frame_rgb, first_loop_target, alpha)
                            hud_opacity = 1.0 - alpha

                    frame_rgba = frame_rgb.convert("RGBA")

                    hud_fx_layer = render_animated_hud_and_fx(
                        t=t,
                        dur=dur,
                        title=sc_title,
                        kicker=sc_kicker,
                        badge=sc_badge,
                        pointer_label=sc_pointer,
                        focus_xy=f_xy,
                        accent=acc,
                        particles_mode=p_mode,
                        show_focus_ring=ring_on,
                    )
                    _overlay_with_alpha(frame_rgba, hud_fx_layer, hud_opacity)

                    sub_strip = render_subtitle_strip(chunks, t)
                    if sub_strip is not None:
                        if hud_opacity < 0.999:
                            temp_sub = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                            temp_sub.alpha_composite(sub_strip, dest=(0, SUBTITLE_STRIP_TOP))
                            _overlay_with_alpha(frame_rgba, temp_sub, hud_opacity)
                        else:
                            frame_rgba.alpha_composite(sub_strip, dest=(0, SUBTITLE_STRIP_TOP))

                    return np.asarray(frame_rgba.convert("RGB"), dtype=np.uint8)

                return make_frame

            v_clip = VideoClip(make_scene_frame_fn(), duration=scene_dur).set_fps(FPS)
            scene_clips.append(v_clip)
            current_time += scene_dur

        total_duration = current_time

        audio_bed = synth_ambient_drone(total_duration, sr=SAMPLE_RATE) * 0.42
        clack_wave = synth_clack(sr=SAMPLE_RATE)
        whoosh_wave = synth_whoosh(sr=SAMPLE_RATE)
        hiss_wave = synth_hiss(sr=SAMPLE_RATE)
        sfx_lookup = {
            "clack": clack_wave,
            "whoosh": whoosh_wave,
            "hiss": hiss_wave,
        }
        for sfx_kind, start_s, gain in sfx_events:
            _mix_sfx_into_bed(audio_bed, sfx_lookup[sfx_kind], start_s, gain=gain)

        audio_bed = np.tanh(audio_bed)
        bed_wav_path = save_wav(audio_bed, os.path.join(tmp_dir, "sfx_drone_bed.wav"), sr=SAMPLE_RATE)
        bed_clip = AudioFileClip(bed_wav_path)

        final_video = None
        final_audio = None
        try:
            final_video = concatenate_videoclips(scene_clips, method="chain")
            final_audio = CompositeAudioClip([bed_clip, *narration_clips]).set_duration(total_duration)
            final_video = final_video.set_audio(final_audio)

            final_video.write_videofile(
                output_path,
                fps=FPS,
                codec="libx264",
                audio_codec="aac",
                preset="medium",
                threads=4,
                audio_fps=SAMPLE_RATE,
                temp_audiofile=os.path.join(tmp_dir, "temp_audio.m4a"),
                remove_temp=True,
            )
        finally:
            if final_video is not None:
                final_video.close()
            if final_audio is not None:
                final_audio.close()
            bed_clip.close()
            for nc in narration_clips:
                nc.close()
            for sc in scene_clips:
                sc.close()

    return output_path
