from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
import uuid

import edge_tts
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from engine.config import ASSETS_DIR, probe_media, resolve_path
from engine.qc import LOUDNORM_LRA, LOUDNORM_TRUE_PEAK_DB, _is_finite_lufs, _parse_loudnorm_json

logger = logging.getLogger("clip_engine")

ANTON_TTF = ASSETS_DIR / "fonts" / "Anton-Regular.ttf"
MONT_EXTRABOLD_TTF = ASSETS_DIR / "fonts" / "Montserrat-ExtraBold.ttf"


def _synthesize_vo_mp3(
    text: str,
    out_mp3: Path,
    *,
    voice: str = "id-ID-ArdiNeural",
    rate: str = "+16%",
    pitch: str = "+4Hz",
) -> float:
    """Synthesize Indonesian neural voiceover via free edge-tts and trim leading/trailing silence."""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    raw_mp3 = out_mp3.parent / f".raw_{out_mp3.name}"

    async def _run() -> None:
        comm = edge_tts.Communicate(text=text.strip(), voice=voice, rate=rate, pitch=pitch)
        await comm.save(str(raw_mp3))

    asyncio.run(_run())
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_mp3),
            "-af",
            "silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.04,"
            "areverse,silenceremove=start_periods=1:start_threshold=-40dB:start_silence=0.06,areverse,"
            "apad=pad_dur=0.22",
            "-ar", "48000", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_mp3),
        ],
        check=True,
        timeout=30,
    )
    raw_mp3.unlink(missing_ok=True)
    probed = probe_media(out_mp3)
    return max(2.2, float(probed.get("duration_sec") or 3.2))


def _fit_font(font_path: Path, text: str, max_w: int, start_size: int, min_size: int = 36) -> ImageFont.FreeTypeFont:
    for sz in range(start_size, min_size - 1, -4):
        fnt = ImageFont.truetype(str(font_path), sz)
        bbox = fnt.getbbox(text, stroke_width=8)
        if (bbox[2] - bbox[0]) <= max_w:
            return fnt
    return ImageFont.truetype(str(font_path), min_size)


def _compose_intro_card_png(
    section_path: Path,
    frame_sec: float,
    *,
    out_png: Path,
    facecam_box: dict[str, float],
    badge_text: str,
    headline_lines: list[dict[str, str]],
    watermark_path: Path | None = None,
    target_w: int = 1080,
    target_h: int = 1920,
) -> Path:
    """Compose explosive 9:16 viral gaming intro card strictly from official stream footage."""
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    raw_frame = out_png.parent / f".frame_{uuid.uuid4().hex[:6]}.png"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, frame_sec):.3f}", "-i", str(section_path),
            "-frames:v", "1", str(raw_frame),
        ],
        check=True,
        timeout=30,
    )

    try:
        src = Image.open(raw_frame).convert("RGBA")
    finally:
        raw_frame.unlink(missing_ok=True)

    sw, sh = src.size
    # 1. Energetic darkened + slightly blurred KOF Legend gameplay backdrop
    game_w = int(sh * (target_w / target_h))
    gx0 = max(0, (sw - game_w) // 2)
    bg = src.crop((gx0, 0, gx0 + game_w, sh)).resize((target_w, target_h), Image.Resampling.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=10))
    bg = ImageEnhance.Brightness(bg).enhance(0.42)
    bg = ImageEnhance.Color(bg).enhance(1.35)

    # Radial spotlight vignette overlay (darker top & bottom for punchy text contrast)
    grad = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad)
    for y in range(target_h):
        # Darken top 20% and bottom 45% smoothly
        if y < int(target_h * 0.22):
            a = int(150 * (1.0 - y / (target_h * 0.22)))
        elif y > int(target_h * 0.50):
            a = int(205 * min(1.0, (y - target_h * 0.50) / (target_h * 0.35)))
        else:
            a = 20
        gd.line([(0, y), (target_w, y)], fill=(8, 8, 16, a))
    canvas = Image.alpha_composite(bg, grad)

    # 2. Split Showcase Card (y=260..930): Left = Crisp KOF Legend Moment | Right = Zoomed Windah Reaction
    card_y, card_h = 260, 670
    gap = 14
    pad_x = 44
    half_w = (target_w - 2 * pad_x - gap) // 2

    # Left: Crisp gameplay center crop
    g_crop_w = int(sh * 0.56)
    g_x0 = max(0, (sw - g_crop_w) // 2)
    game_panel = src.crop((g_x0, int(sh * 0.04), g_x0 + g_crop_w, int(sh * 0.92)))
    game_panel = ImageEnhance.Contrast(game_panel).enhance(1.12)
    game_panel = ImageEnhance.Color(game_panel).enhance(1.18)
    game_panel = game_panel.resize((half_w, card_h), Image.Resampling.LANCZOS)

    # Right: Zoomed Windah facecam
    fx = int(sw * facecam_box["x"])
    fy = int(sh * facecam_box["y"])
    fw = int(sw * facecam_box["w"])
    fh = int(sh * facecam_box["h"])
    cam_crop = src.crop((fx, fy, min(sw, fx + fw), min(sh, fy + fh)))
    # Fit aspect ratio to (half_w, card_h) by center-cropping width/height cleanly
    cam_ar = cam_crop.width / max(1, cam_crop.height)
    pane_ar = half_w / card_h
    if cam_ar > pane_ar:
        nw = int(cam_crop.height * pane_ar)
        ox = (cam_crop.width - nw) // 2
        cam_crop = cam_crop.crop((ox, 0, ox + nw, cam_crop.height))
    else:
        nh = int(cam_crop.width / pane_ar)
        oy = max(0, (cam_crop.height - nh) // 3)
        cam_crop = cam_crop.crop((0, oy, cam_crop.width, min(cam_crop.height, oy + nh)))
    cam_panel = ImageEnhance.Contrast(cam_crop).enhance(1.08)
    cam_panel = cam_panel.resize((half_w, card_h), Image.Resampling.LANCZOS)

    # Rounded mask + glowing gold/white frame for both panels
    def _paste_framed(panel: Image.Image, px: int, py: int, border_col: tuple[int, int, int, int]) -> None:
        bw = 6
        frame_im = Image.new("RGBA", (panel.width + bw * 2, panel.height + bw * 2), (0, 0, 0, 0))
        fd = ImageDraw.Draw(frame_im)
        fd.rounded_rectangle([0, 0, frame_im.width - 1, frame_im.height - 1], radius=28, fill=border_col)
        mask = Image.new("L", (panel.width, panel.height), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, panel.width - 1, panel.height - 1], radius=22, fill=255)
        frame_im.paste(panel, (bw, bw), mask)
        canvas.alpha_composite(frame_im, (px - bw, py - bw))

    _paste_framed(game_panel, pad_x, card_y, (255, 224, 40, 240))
    _paste_framed(cam_panel, pad_x + half_w + gap, card_y, (255, 65, 65, 245))

    draw = ImageDraw.Draw(canvas)

    # 3. Top Hook Badge Pill (y=150..225)
    if badge_text.strip():
        b_font = _fit_font(MONT_EXTRABOLD_TTF, badge_text.upper(), target_w - 180, 42, 28)
        tb = draw.textbbox((0, 0), badge_text.upper(), font=b_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx0 = (target_w - tw) // 2 - 34
        bx1 = (target_w + tw) // 2 + 34
        by0 = 152
        by1 = by0 + th + 30
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=20, fill=(235, 32, 32, 245), outline=(255, 230, 60, 255), width=4)
        draw.text((target_w // 2, by0 + (by1 - by0) // 2 - 2), badge_text.upper(), font=b_font, fill=(255, 255, 255, 255), anchor="mm")

    # 4. Giant Stacked Viral Headline (y=985..1370 — strictly ABOVE MotionKlip watermark at y=1445..1615!)
    cur_y = 995
    for line_spec in headline_lines[:3]:
        txt = str(line_spec.get("text") or "").upper().strip()
        if not txt:
            continue
        color = str(line_spec.get("color") or "#FFFFFF")
        fnt = _fit_font(ANTON_TTF, txt, target_w - 96, 118, 60)
        bb = draw.textbbox((0, 0), txt, font=fnt, stroke_width=10)
        lh = bb[3] - bb[1]
        # Drop shadow
        draw.text((target_w // 2 + 6, cur_y + lh // 2 + 8), txt, font=fnt, fill=(0, 0, 0, 210), anchor="mm", stroke_width=10, stroke_fill=(0, 0, 0, 210))
        draw.text((target_w // 2, cur_y + lh // 2), txt, font=fnt, fill=color, anchor="mm", stroke_width=10, stroke_fill=(10, 10, 10, 255))
        cur_y += lh + 26

    # 5. Official MotionKlip 1080x1920 watermark ALWAYS on top
    if watermark_path and watermark_path.is_file():
        wm = Image.open(watermark_path).convert("RGBA").resize((target_w, target_h), Image.Resampling.LANCZOS)
        canvas = Image.alpha_composite(canvas, wm)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_png, quality=95)
    return out_png


def build_vo_hook_intro(
    *,
    section_path: Path,
    trim_offset: float,
    clip_duration: float,
    vo_hook: dict[str, Any],
    campaign_cfg: dict[str, Any],
    work_dir: Path,
    clip_slug: str,
    target_w: int = 1080,
    target_h: int = 1920,
    target_fps: int = 30,
) -> dict[str, Any]:
    """Build animated 3-4s Indonesian Neural VO Hook Intro MP4 + Thumbnail PNG."""
    hooks_dir = work_dir / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)

    vo_text = str(vo_hook.get("text") or "").strip()
    if not vo_text:
        raise ValueError("vo_hook.text wajib diisi.")

    vo_mp3 = hooks_dir / f"{clip_slug}_vo.mp3"
    vo_dur = _synthesize_vo_mp3(
        vo_text,
        vo_mp3,
        voice=str(vo_hook.get("voice") or "id-ID-ArdiNeural"),
        rate=str(vo_hook.get("rate") or "+16%"),
        pitch=str(vo_hook.get("pitch") or "+4Hz"),
    )

    teaser_rel = float(vo_hook.get("teaser_frame_sec", min(clip_duration * 0.5, 10.0)))
    facecam_box = campaign_cfg.get("video", {}).get("region_facecam") or {"x": 0.78, "y": 0.65, "w": 0.22, "h": 0.30}
    if not isinstance(facecam_box, dict):
        facecam_box = {"x": 0.78, "y": 0.65, "w": 0.22, "h": 0.30}

    wm_raw = str(campaign_cfg.get("watermark", {}).get("path") or "").strip()
    wm_path = Path(wm_raw) if (wm_raw and Path(wm_raw).is_file()) else None

    card_png = hooks_dir / f"{clip_slug}_intro_card.png"
    _compose_intro_card_png(
        section_path,
        trim_offset + teaser_rel,
        out_png=card_png,
        facecam_box=facecam_box,
        badge_text=str(vo_hook.get("badge") or "KOF LEGEND x WINDAH"),
        headline_lines=list(vo_hook.get("headline_lines") or []),
        watermark_path=wm_path,
        target_w=target_w,
        target_h=target_h,
    )

    # Animate intro card with dynamic punch-in zoom + VO + Boom Impact + Whoosh + ducked BGM
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    intro_mp4 = hooks_dir / f"{clip_slug}_intro.mp4"
    sfx_in = resolve_path(vo_hook.get("sfx_in") or "assets/sfx/boom_impact.wav")
    sfx_out = resolve_path(vo_hook.get("sfx_out") or "assets/sfx/whoosh.wav")
    bgm_raw = str(campaign_cfg.get("audio", {}).get("bgm_path") or "").strip()
    bgm_path = Path(bgm_raw) if (bgm_raw and Path(bgm_raw).is_file()) else None

    frames = max(30, int(round(vo_dur * target_fps)))
    inputs = [
        "-loop", "1", "-t", f"{vo_dur:.3f}", "-i", str(card_png),
        "-i", str(vo_mp3),
    ]
    filter_parts = [
        f"[0:v]zoompan=z='min(1.09,1+0.0012*on)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={target_w}x{target_h}:fps={target_fps},setsar=1[v_intro]",
        f"[1:a]atrim=0:{vo_dur:.3f},asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=1.15[a_vo]",
    ]
    mix_labels = ["[a_vo]"]
    next_idx = 2

    if sfx_in and sfx_in.is_file():
        inputs += ["-i", str(sfx_in)]
        filter_parts.append(
            f"[{next_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.55[a_sfx_in]"
        )
        mix_labels.append("[a_sfx_in]")
        next_idx += 1

    if sfx_out and sfx_out.is_file():
        inputs += ["-i", str(sfx_out)]
        delay_ms = max(0, int(round((vo_dur - 0.30) * 1000)))
        filter_parts.append(
            f"[{next_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.60,adelay={delay_ms}:all=1[a_sfx_out]"
        )
        mix_labels.append("[a_sfx_out]")
        next_idx += 1

    if bgm_path:
        inputs += ["-stream_loop", "-1", "-i", str(bgm_path)]
        filter_parts.append(
            f"[{next_idx}:a]atrim=0:{vo_dur:.3f},asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume=0.11[a_bgm_in]"
        )
        mix_labels.append("[a_bgm_in]")
        next_idx += 1

    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,aresample=48000[a_intro]"
    )

    script_p = hooks_dir / f".intro_fc_{os.getpid()}_{uuid.uuid4().hex[:6]}.txt"
    script_p.write_text(";\n".join(filter_parts), encoding="utf-8")
    try:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                *inputs,
                "-filter_complex_script", str(script_p),
                "-map", "[v_intro]", "-map", "[a_intro]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-fps_mode", "cfr", "-r", str(target_fps), "-g", str(target_fps * 2),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                "-t", f"{vo_dur:.3f}",
                str(intro_mp4),
            ],
            check=True,
            timeout=120,
        )
    finally:
        script_p.unlink(missing_ok=True)

    return {
        "intro_mp4": intro_mp4,
        "card_png": card_png,
        "intro_duration": round(vo_dur, 3),
    }


def concat_intro_with_body_and_sfx(
    *,
    intro_mp4: Path,
    body_mp4: Path,
    out_mp4: Path,
    intro_duration: float,
    sfx_events: list[dict[str, Any]] | None = None,
    target_fps: int = 30,
    crf: int = 20,
    preset: str = "veryfast",
    target_lufs: float = -14.0,
) -> Path:
    """Seamlessly concat VO intro + main edited clip, mix timed body SFX cues, and apply final 2-pass loudnorm."""
    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    valid_events: list[tuple[Path, float, float]] = []
    for ev in (sfx_events or []):
        p = resolve_path(ev.get("path"))
        if p and p.is_file():
            at_sec = max(0.0, intro_duration + float(ev.get("at_sec", 0.0)))
            vol = float(ev.get("volume", 0.55))
            valid_events.append((p, at_sec, vol))

    inputs = ["-i", str(intro_mp4), "-i", str(body_mp4)]
    audio_parts = [
        "[0:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a0]",
        "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[a1]",
        "[a0][a1]concat=n=2:v=0:a=1[a_cat]",
    ]
    mix_labels = ["[a_cat]"]
    next_idx = 2
    for i, (sp, at_s, vol) in enumerate(valid_events):
        inputs += ["-i", str(sp)]
        delay_ms = int(round(at_s * 1000))
        audio_parts.append(
            f"[{next_idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume={vol:.2f},adelay={delay_ms}:all=1[asfx{i}]"
        )
        mix_labels.append(f"[asfx{i}]")
        next_idx += 1

    if len(mix_labels) > 1:
        audio_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0[a_pre]"
        )
    else:
        audio_parts[-1] = audio_parts[-1].replace("[a_cat]", "[a_pre]")

    # Pass 1 loudnorm on combined audio
    p1_script = out_mp4.parent / f".cat_ln1_{os.getpid()}_{uuid.uuid4().hex[:6]}.txt"
    p1_script.write_text(
        ";\n".join(
            audio_parts
            + [f"[a_pre]loudnorm=I={target_lufs:.1f}:TP={LOUDNORM_TRUE_PEAK_DB:.1f}:LRA={LOUDNORM_LRA:.1f}:print_format=json[a_m]"]
        ),
        encoding="utf-8",
    )
    try:
        p1 = subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-nostats",
                *inputs, "-vn", "-filter_complex_script", str(p1_script),
                "-map", "[a_m]", "-f", "null", "-",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        )
    finally:
        p1_script.unlink(missing_ok=True)
    stats = _parse_loudnorm_json(p1.stderr or "") if p1.returncode == 0 else None

    if stats and _is_finite_lufs(stats.get("input_i")) and _is_finite_lufs(stats.get("input_tp")) and _is_finite_lufs(stats.get("input_thresh")):
        ln_filter = (
            f"[a_pre]loudnorm=I={target_lufs:.1f}:TP={LOUDNORM_TRUE_PEAK_DB:.1f}:LRA={LOUDNORM_LRA:.1f}"
            f":measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
            f":measured_LRA={stats.get('input_lra', '7.0')}:measured_thresh={stats['input_thresh']}"
            f":offset={stats.get('target_offset', '0.0')}:linear=true,aresample=48000[a_final]"
        )
    else:
        ln_filter = "[a_pre]aresample=48000[a_final]"

    full_parts = [
        "[0:v]setpts=PTS-STARTPTS[v0]",
        "[1:v]setpts=PTS-STARTPTS[v1]",
        "[v0][v1]concat=n=2:v=1:a=0[v_final]",
        *audio_parts,
        ln_filter,
    ]
    p2_script = out_mp4.parent / f".cat_fc_{os.getpid()}_{uuid.uuid4().hex[:6]}.txt"
    p2_script.write_text(";\n".join(full_parts), encoding="utf-8")
    try:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                *inputs,
                "-filter_complex_script", str(p2_script),
                "-map", "[v_final]", "-map", "[a_final]",
                "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-fps_mode", "cfr", "-r", str(target_fps), "-g", str(target_fps * 2),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            timeout=600,
        )
    finally:
        p2_script.unlink(missing_ok=True)
    return out_mp4
