from __future__ import annotations

from contextlib import contextmanager
import ctypes
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Iterator
import uuid

import yt_dlp

from engine.config import OUTPUT_DIR, WORK_DIR, deep_merge, load_campaign, probe_media, slugify
from engine.framing import analyze_face_follow_track, build_layout_filtergraph
from engine.ingest import attach_video_to_source, canonical_youtube_url, load_source
from engine.pacing import (
    build_audio_keep_segments_filter,
    build_video_keep_segments_filter,
    compute_jumpcut_plan,
    remap_track_for_keep_segments,
    remap_words_for_keep_segments,
)
from engine.qc import LOUDNORM_LRA, LOUDNORM_TRUE_PEAK_DB, MIN_VALID_VIDEO_BYTES, _is_finite_lufs, _parse_loudnorm_json, run_qc_and_write_meta
from engine.subtitle_ass import FONTS_DIR, build_ass_karaoke, write_ass_file
from engine.transcribe import load_transcript, transcribe_clip_words

logger = logging.getLogger("clip_engine")

RENDER_MARGIN_SEC = 5.0
SECTION_TIMEOUT_SEC = 90
ENCODE_TIMEOUT_SEC = 1800

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


class RenderError(RuntimeError):
    """Raised when a render pipeline stage fails."""


@contextmanager
def prevent_windows_sleep() -> Iterator[None]:
    activated = False
    if sys.platform == "win32":
        try:
            activated = bool(ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED))
        except Exception:
            activated = False
    try:
        yield
    finally:
        if sys.platform == "win32" and activated:
            try:
                ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
            except Exception:
                pass


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows/POSIX path for FFmpeg libass filter option values."""
    return str(path.resolve()).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _run_ffmpeg_draining(cmd: list[str], *, timeout: int) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for ln in iter(proc.stderr.readline, ""):
                stderr_lines.append(ln)
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t = threading.Thread(target=_drain_stderr, daemon=True)
    t.start()
    try:
        if proc.stdout is not None:
            proc.stdout.read()
            proc.stdout.close()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise RenderError(f"FFmpeg timeout melebihi {timeout} detik.")
    finally:
        t.join(timeout=3)
    return int(proc.returncode or 0), "".join(stderr_lines).strip()


def _pick_youtube_stream(info: dict[str, Any], target_height: int, prefer_hls: bool = True) -> dict[str, Any] | None:
    formats = [f for f in (info.get("formats") or []) if isinstance(f, dict) and f.get("url")]
    video_le: list[dict[str, Any]] = []
    video_gt: list[dict[str, Any]] = []
    audio_cands: list[dict[str, Any]] = []

    for fmt in formats:
        vcodec = fmt.get("vcodec")
        acodec = fmt.get("acodec")
        proto = str(fmt.get("protocol") or "").lower()
        height = int(fmt.get("height") or 0)
        has_v = vcodec not in (None, "none")
        has_a = acodec not in (None, "none")
        is_http_or_hls = proto in ("https", "http") or "m3u8" in proto
        if not is_http_or_hls:
            continue
        if has_a and not has_v:
            audio_cands.append(fmt)
        if not has_v or height <= 0:
            continue
        (video_le if height <= target_height else video_gt).append(fmt)

    def _rank(fmt: dict[str, Any]) -> tuple[int, int, int, int, float]:
        proto = str(fmt.get("protocol") or "").lower()
        is_hls = 1 if "m3u8" in proto else 0
        has_a = 1 if fmt.get("acodec") not in (None, "none") else 0
        is_avc1 = 1 if str(fmt.get("vcodec") or "").lower().startswith("avc1") else 0
        return (int(fmt.get("height") or 0), is_hls if prefer_hls else (1 - is_hls), is_avc1, has_a, float(fmt.get("fps") or 0.0))

    chosen = None
    if video_le:
        video_le.sort(key=_rank, reverse=True)
        chosen = video_le[0]
    elif video_gt:
        video_gt.sort(key=lambda f: int(f.get("height") or 99999))
        chosen = video_gt[0]
    if chosen is None:
        return None

    has_audio = chosen.get("acodec") not in (None, "none")
    best_audio = None
    if not has_audio and audio_cands:
        audio_cands.sort(key=lambda a: (0 if "m3u8" in str(a.get("protocol") or "").lower() else 1, -float(a.get("abr") or 0.0)))
        best_audio = audio_cands[0]

    return {
        "video_url": str(chosen["url"]),
        "video_headers": dict(chosen.get("http_headers") or {}),
        "has_audio": has_audio,
        "audio_url": str(best_audio["url"]) if best_audio else None,
        "audio_headers": dict(best_audio.get("http_headers") or {}) if best_audio else None,
    }


def _format_headers_arg(headers: dict[str, str] | None) -> str:
    if not headers:
        return ""
    return "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k and v)


def _extract_youtube_section(
    src: dict[str, Any],
    margin_start: float,
    margin_end: float,
    section_dur: float,
    target_height: int,
    work_dir: Path,
    tmp_out: Path,
    ffmpeg_bin: str,
) -> None:
    video_id = str(src["video_id"])
    yt_url = canonical_youtube_url(video_id)
    cookies = Path(src["cookies_path"]) if src.get("cookies_path") else None
    local_audio = next(
        (p for p in sorted(work_dir.glob("audio.*")) if p.suffix.lower() not in (".part", ".ytdl", ".temp") and p.stat().st_size > 1024),
        None,
    )

    last_err: Exception | None = None
    for prefer_hls in (True, False):
        for clients in (None, ["android", "web"], ["ios", "web_embedded", "mweb"]):
            opts: dict[str, Any] = {"skip_download": True, "quiet": True, "no_warnings": True, "nocheckcertificate": True}
            if clients is not None:
                opts["extractor_args"] = {"youtube": {"player_client": clients}}
            if cookies and cookies.is_file():
                opts["cookiefile"] = str(cookies)
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(yt_url, download=False)
                stream = _pick_youtube_stream(info, target_height=target_height, prefer_hls=prefer_hls) if isinstance(info, dict) else None
                if not stream:
                    continue

                cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
                vh = _format_headers_arg(stream["video_headers"])
                if vh:
                    cmd += ["-headers", vh]
                cmd += ["-ss", f"{margin_start:.3f}", "-i", stream["video_url"]]

                if local_audio is not None:
                    cmd += ["-ss", f"{margin_start:.3f}", "-i", str(local_audio), "-map", "0:v:0", "-map", "1:a:0"]
                elif stream["has_audio"]:
                    cmd += ["-map", "0:v:0", "-map", "0:a:0"]
                elif stream["audio_url"]:
                    ah = _format_headers_arg(stream["audio_headers"])
                    if ah:
                        cmd += ["-headers", ah]
                    cmd += ["-ss", f"{margin_start:.3f}", "-i", stream["audio_url"], "-map", "0:v:0", "-map", "1:a:0"]
                else:
                    continue

                cmd += [
                    "-t", f"{section_dur:.3f}", "-shortest",
                    "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(tmp_out),
                ]
                rc, err = _run_ffmpeg_draining(cmd, timeout=SECTION_TIMEOUT_SEC)
                if rc == 0 and tmp_out.is_file() and tmp_out.stat().st_size > MIN_VALID_VIDEO_BYTES:
                    return
                last_err = RenderError(f"FFmpeg stream section exit {rc}: {err[-200:]}")
                tmp_out.unlink(missing_ok=True)
            except Exception as exc:
                last_err = exc
                tmp_out.unlink(missing_ok=True)

    # Final fallback: yt-dlp download_ranges
    from yt_dlp.utils import download_range_func

    token = uuid.uuid4().hex[:8]
    fallback_tmpl = str(tmp_out.parent / f".yt_sec_{token}.%(ext)s")
    ydl_opts: dict[str, Any] = {
        "format": f"bestvideo[height<={target_height}][vcodec^=avc1]+bestaudio/bestvideo[height<={target_height}]+bestaudio/best[height<={target_height}]",
        "outtmpl": fallback_tmpl,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "nocheckcertificate": True,
        "download_ranges": download_range_func(None, [(margin_start, margin_end)]),
        "force_keyframes_at_cuts": True,
    }
    if cookies and cookies.is_file():
        ydl_opts["cookiefile"] = str(cookies)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([yt_url])
    for cand in sorted(tmp_out.parent.glob(f".yt_sec_{token}.*")):
        if cand.suffix.lower() not in (".part", ".ytdl", ".temp") and cand.stat().st_size > MIN_VALID_VIDEO_BYTES:
            os.replace(cand, tmp_out)
            return
    raise RenderError(f"Gagal mengambil segmen YouTube: {last_err}")


def extract_clip_section(
    src: dict[str, Any],
    *,
    start: float,
    end: float,
    target_height: int,
    work_dir: Path,
    clip_slug: str,
) -> dict[str, Any]:
    """Pull only [start-5s, end+5s] high-res mezzanine section without full 1h VOD decode/download."""
    if end <= start:
        raise RenderError(f"Timestamp klip tidak valid: start={start}, end={end}")
    raw_dur = float(src.get("duration") or 0.0)
    eff_end = min(end, raw_dur) if raw_dur > start + 1.0 else end
    clip_dur = round(eff_end - start, 3)
    if clip_dur <= 0.5:
        raise RenderError("Durasi klip terlalu pendek.")

    margin_start = round(max(0.0, start - RENDER_MARGIN_SEC), 3)
    trim_offset = round(start - margin_start, 3)
    margin_end = round(eff_end + RENDER_MARGIN_SEC, 3)
    if raw_dur > eff_end:
        margin_end = round(min(margin_end, raw_dur), 3)
    section_dur = round(max(clip_dur + trim_offset, margin_end - margin_start), 3)

    sections_dir = work_dir / "sections"
    sections_dir.mkdir(parents=True, exist_ok=True)
    section_path = sections_dir / f"{clip_slug}.mp4"
    meta_path = sections_dir / f"{clip_slug}.meta.json"

    if section_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                abs(float(meta.get("start", -1)) - start) < 0.05
                and abs(float(meta.get("end", -1)) - eff_end) < 0.05
                and int(meta.get("target_height", 0)) >= target_height
                and section_path.stat().st_size > MIN_VALID_VIDEO_BYTES
            ):
                probed = probe_media(section_path)
                if probed["has_video"] and probed["has_audio"]:
                    return {
                        "section_path": section_path,
                        "trim_offset": float(meta["trim_offset"]),
                        "clip_duration": clip_dur,
                        "src_w": probed["width"],
                        "src_h": probed["height"],
                        "src_fps": probed["fps"],
                        "cached": True,
                    }
        except Exception:
            pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFmpeg tidak ditemukan di PATH.")

    tmp_path = sections_dir / f".{clip_slug}_{os.getpid()}_{uuid.uuid4().hex[:6]}.tmp.mp4"
    mode = src.get("mode")
    try:
        if mode in ("local", "dropbox_downloaded", "dropbox_range"):
            input_arg = str(src["direct_url"]) if mode == "dropbox_range" else str(src["local_path"])
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{margin_start:.3f}",
                "-i", input_arg,
                "-t", f"{section_dur:.3f}",
                "-map", "0:v:0", "-map", "0:a:0",
                "-c:v", "libx264", "-preset", "superfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
                str(tmp_path),
            ]
            rc, err = _run_ffmpeg_draining(cmd, timeout=SECTION_TIMEOUT_SEC)
            if rc != 0 or not tmp_path.is_file() or tmp_path.stat().st_size <= MIN_VALID_VIDEO_BYTES:
                raise RenderError(f"FFmpeg section extract gagal (exit {rc}): {err[-300:]}")
        elif mode == "youtube":
            _extract_youtube_section(src, margin_start, margin_end, section_dur, target_height, work_dir, tmp_path, ffmpeg_bin)
        else:
            raise RenderError(f"Source mode '{mode}' belum memiliki video untuk dirender. Berikan --video atau plan['video'].")

        probed = probe_media(tmp_path)
        if not probed["has_video"] or not probed["has_audio"]:
            raise RenderError("Section hasil ekstraksi tidak memiliki stream video & audio lengkap.")
        if probed["duration_sec"] < trim_offset + clip_dur - 0.3:
            trim_offset = round(max(0.0, (probed["duration_sec"] - clip_dur) / 2.0), 3)

        os.replace(tmp_path, section_path)
        meta_path.write_text(
            json.dumps(
                {
                    "start": start,
                    "end": eff_end,
                    "target_height": target_height,
                    "trim_offset": trim_offset,
                    "clip_duration": clip_dur,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "section_path": section_path,
        "trim_offset": trim_offset,
        "clip_duration": clip_dur,
        "src_w": probed["width"],
        "src_h": probed["height"],
        "src_fps": probed["fps"],
        "cached": False,
    }


def _watermark_overlay_expr(position: str, target_w: int, target_h: int) -> str:
    pad_x = max(24, int(round(target_w * 0.04)))
    pad_top = max(32, int(round(target_h * 0.045)))
    pad_bot = max(120, int(round(target_h * 0.22)))
    if position == "top_left":
        return f"x={pad_x}:y={pad_top}"
    if position == "bottom_left":
        return f"x={pad_x}:y=H-h-{pad_bot}"
    if position == "bottom_right":
        return f"x=W-w-{pad_x}:y=H-h-{pad_bot}"
    if position == "bottom_center":
        pad_bc = max(96, int(round(target_h * 0.10)))
        return f"x=(W-w)/2:y=H-h-{pad_bc}"
    if position == "center":
        return "x=(W-w)/2:y=(H-h)/2"
    return f"x=W-w-{pad_x}:y={pad_top}"


def _build_audio_mix_parts(
    *,
    trim_offset: float,
    clip_duration: float,
    orig_vol: float,
    keep_segments: list[list[float]] | None,
    music_input_idx: int | None,
    music_vol: float,
    ducking: bool,
    out_label: str = "[a_mixed]",
) -> list[str]:
    dur = max(0.2, float(clip_duration))
    has_music = music_input_idx is not None and music_vol > 0.0
    parts: list[str] = []

    if keep_segments:
        parts.extend(build_audio_keep_segments_filter(0, trim_offset, keep_segments, out_label="[a_orig_kc]"))
        if not has_music:
            if orig_vol < 0.999:
                parts.append(f"[a_orig_kc]volume={orig_vol:.3f}{out_label}")
            else:
                parts[-1] = parts[-1].removesuffix("[a_orig_kc]") + out_label
            return parts
        if ducking:
            vol_pre = f"volume={orig_vol:.3f}," if orig_vol < 0.999 else ""
            parts.append(f"[a_orig_kc]{vol_pre}asplit=2[a_speech][a_sc]")
        elif orig_vol < 0.999:
            parts.append(f"[a_orig_kc]volume={orig_vol:.3f}[a_speech]")
        else:
            parts[-1] = parts[-1].removesuffix("[a_orig_kc]") + "[a_speech]"
    else:
        vol_suf = f",volume={orig_vol:.3f}" if orig_vol < 0.999 else ""
        orig_trim = (
            f"[0:a]atrim=start={max(0.0, trim_offset):.3f}:duration={dur:.3f},"
            f"asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo{vol_suf}"
        )
        if not has_music:
            return [f"{orig_trim}{out_label}"]
        if ducking:
            parts.append(f"{orig_trim},asplit=2[a_speech][a_sc]")
        else:
            parts.append(f"{orig_trim}[a_speech]")

    fade_in = min(0.30, dur * 0.10)
    fade_out_d = min(1.20, dur * 0.25)
    fade_out_st = max(0.0, dur - fade_out_d)
    bgm_pad = "[a_bgm_pre]" if ducking else "[a_bgm]"
    parts.append(
        f"[{music_input_idx}:a]atrim=start=0:duration={dur:.3f},asetpts=PTS-STARTPTS,"
        f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
        f"volume={music_vol:.3f},afade=t=in:st=0:d={fade_in:.2f},afade=t=out:st={fade_out_st:.2f}:d={fade_out_d:.2f}{bgm_pad}"
    )
    if ducking:
        parts.append(
            "[a_bgm_pre][a_sc]sidechaincompress="
            "threshold=0.02:ratio=8:attack=15:release=350:makeup=1:knee=3:detection=rms:link=average[a_bgm]"
        )
    parts.append(f"[a_speech][a_bgm]amix=inputs=2:duration=first:dropout_transition=0:normalize=0{out_label}")
    return parts


def _measure_loudnorm_pass1(
    section_path: Path,
    *,
    trim_offset: float,
    clip_duration: float,
    orig_vol: float,
    keep_segments: list[list[float]] | None,
    music_file: Path | None,
    music_vol: float,
    ducking: bool,
    target_lufs: float,
    ffmpeg_bin: str,
) -> dict[str, Any]:
    extra_inputs: list[str] = []
    music_idx: int | None = None
    if music_file is not None and music_file.is_file() and music_vol > 0.0:
        music_idx = 1
        extra_inputs = ["-stream_loop", "-1", "-i", str(music_file)]

    parts = _build_audio_mix_parts(
        trim_offset=trim_offset,
        clip_duration=clip_duration,
        orig_vol=orig_vol,
        keep_segments=keep_segments,
        music_input_idx=music_idx,
        music_vol=music_vol,
        ducking=ducking,
        out_label="[a_mixed]",
    )
    parts.append(
        f"[a_mixed]loudnorm=I={target_lufs:.1f}:TP={LOUDNORM_TRUE_PEAK_DB:.1f}:LRA={LOUDNORM_LRA:.1f}:print_format=json[a_measure]"
    )
    script_path = section_path.parent / f".ln_p1_{os.getpid()}_{uuid.uuid4().hex[:6]}.txt"
    script_path.write_text(";\n".join(parts), encoding="utf-8")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin, "-y", "-hide_banner", "-nostats",
                "-i", str(section_path), *extra_inputs,
                "-vn", "-filter_complex_script", str(script_path),
                "-map", "[a_measure]", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    finally:
        script_path.unlink(missing_ok=True)

    if proc.returncode != 0:
        raise RenderError(f"Loudnorm pass 1 gagal (exit {proc.returncode}): {(proc.stderr or '')[-300:]}")
    stats = _parse_loudnorm_json(proc.stderr or "")
    if not stats or not (_is_finite_lufs(stats.get("input_i")) and _is_finite_lufs(stats.get("input_tp")) and _is_finite_lufs(stats.get("input_thresh"))):
        return {"linear_ready": False}
    return {
        "linear_ready": True,
        "input_i": str(stats["input_i"]),
        "input_tp": str(stats["input_tp"]),
        "input_lra": str(stats.get("input_lra", "7.0")),
        "input_thresh": str(stats["input_thresh"]),
        "target_offset": str(stats.get("target_offset", "0.0")),
    }


def _video_encoder_args(encoder: str, crf: int, preset: str, fps: int) -> list[str]:
    gop = max(30, int(fps) * 2)
    if encoder == "h264_amf":
        return [
            "-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp",
            "-qp_i", str(crf), "-qp_p", str(crf),
            "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-r", str(fps), "-g", str(gop),
        ]
    return [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-r", str(fps), "-g", str(gop),
    ]


def render_single_clip(
    *,
    source_id: str,
    src: dict[str, Any],
    campaign_cfg: dict[str, Any],
    clip_spec: dict[str, Any],
    pass1_segments: list[dict[str, Any]],
    transcribe_backend: str = "auto",
    whisper_model: str = "small",
) -> dict[str, Any]:
    """Execute full 8-stage open-source render + QC pipeline for one clip."""
    t0 = time.perf_counter()
    cfg = load_campaign_from_dict(campaign_cfg, clip_spec.get("overrides")) if clip_spec.get("overrides") else campaign_cfg

    start = float(clip_spec["start"])
    end = float(clip_spec["end"])
    title = str(clip_spec.get("title") or clip_spec.get("slug") or f"clip_{int(start)}_{int(end)}")
    clip_slug = slugify(str(clip_spec.get("slug") or title), max_len=48)
    work_dir = WORK_DIR / source_id

    video_cfg = cfg["video"]
    pacing_cfg = cfg["pacing"]
    audio_cfg = cfg["audio"]
    wm_cfg = cfg["watermark"]
    target_w = int(video_cfg["width"])
    target_h = int(video_cfg["height"])
    target_fps = int(video_cfg["fps"])
    source_target_h = 720 if target_w <= 720 else 1080

    # Stage 1: Partial section pull
    sec_info = extract_clip_section(
        src,
        start=start,
        end=end,
        target_height=source_target_h,
        work_dir=work_dir,
        clip_slug=clip_slug,
    )
    section_path: Path = sec_info["section_path"]
    trim_offset = float(sec_info["trim_offset"])
    raw_clip_dur = float(sec_info["clip_duration"])

    # Stage 2: Pass 2 word transcript
    word_res = transcribe_clip_words(
        section_path,
        trim_offset,
        raw_clip_dur,
        work_dir=work_dir,
        clip_slug=clip_slug,
        lang=cfg.get("language"),
        backend=transcribe_backend,
        model=whisper_model,
        pass1_segments=pass1_segments,
        clip_start_abs=start,
        clip_end_abs=end,
    )
    words = list(word_res.get("words") or [])

    # Stage 3: Pacing (jump-cut)
    jc_plan = compute_jumpcut_plan(
        section_path=section_path,
        trim_offset=trim_offset,
        clip_duration=raw_clip_dur,
        words=words,
        remove_silence=bool(pacing_cfg.get("remove_silence", True)),
        remove_fillers=bool(pacing_cfg.get("remove_fillers", True)),
        min_silence_sec=float(pacing_cfg.get("min_silence_sec", 0.45)),
        padding_sec=float(pacing_cfg.get("padding_sec", 0.08)),
        silence_db=float(pacing_cfg.get("silence_db", -35.0)),
    )
    keep_segments = jc_plan["keep_segments"] if jc_plan.get("applied") else None
    effective_dur = float(jc_plan["effective_duration"]) if keep_segments else raw_clip_dur
    if keep_segments:
        words = remap_words_for_keep_segments(words, keep_segments)

    # Stage 4: Framing (YuNet face_follow / letterbox_portrait / fitblur / split)
    layout = str(video_cfg.get("layout", "crop916"))
    face_follow = bool(video_cfg.get("face_follow", True))
    track = None
    if layout in ("crop916", "letterbox_portrait") and face_follow:
        track_aspect = (
            target_w / max(2, target_h - int(round(target_h * 0.154)) - int(round(target_h * 0.184)))
            if layout == "letterbox_portrait"
            else target_w / max(1, target_h)
        )
        track = analyze_face_follow_track(
            section_path,
            start_sec=trim_offset,
            duration_sec=raw_clip_dur,
            target_aspect=track_aspect,
        )
        if keep_segments and not track.get("fallback_static", True):
            track = remap_track_for_keep_segments(track, keep_segments)

    layout_built = build_layout_filtergraph(
        src_w=int(sec_info["src_w"]),
        src_h=int(sec_info["src_h"]),
        layout=layout,
        target_w=target_w,
        target_h=target_h,
        face_follow=face_follow,
        region_facecam=video_cfg.get("region_facecam", "bottom_right"),
        track=track,
        input_label="[v_trim]",
        output_label="[v_layout]",
    )

    # Stage 5: Subtitle & Hook ASS
    ass_path: Path | None = None
    hook_text_val = str(clip_spec.get("hook_text") or "")
    cap_enabled = bool(cfg["caption"].get("enabled", True)) and bool(words)
    hk_enabled = bool(cfg["hook_text"].get("enabled", True)) and bool(hook_text_val.strip())
    if cap_enabled or hk_enabled:
        ass_built = build_ass_karaoke(
            words,
            clip_duration=effective_dur,
            caption_cfg=cfg["caption"],
            hook_cfg=cfg["hook_text"],
            hook_text_value=hook_text_val,
            play_res_x=target_w,
            play_res_y=target_h,
        )
        ass_path = write_ass_file(work_dir / "ass" / f"{clip_slug}.ass", ass_built["ass_content"])

    # Stage 6: Audio finishing
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RenderError("FFmpeg tidak ditemukan di PATH.")

    audio_mode = str(audio_cfg.get("mode", "normal")).lower()
    orig_vol = float(audio_cfg.get("original_volume", 0.01 if audio_mode == "music_1pct" else 1.0))
    target_lufs = float(audio_cfg.get("loudness_target", -14.0))

    music_file: Path | None = None
    music_vol = 0.0
    ducking = False
    loudnorm_bypassed = False

    if audio_mode == "music_1pct":
        loudnorm_bypassed = True
        orig_vol = min(0.10, orig_vol)
        track_raw = str(audio_cfg.get("campaign_track_path") or "").strip()
        if track_raw and Path(track_raw).is_file():
            music_file = Path(track_raw)
            music_vol = float(audio_cfg.get("campaign_track_volume", 1.0))
    else:
        bgm_raw = str(audio_cfg.get("bgm_path") or "").strip()
        if bgm_raw and Path(bgm_raw).is_file() and float(audio_cfg.get("bgm_volume", 0.0)) > 0.0:
            music_file = Path(bgm_raw)
            music_vol = float(audio_cfg.get("bgm_volume", 0.06))
            ducking = bool(audio_cfg.get("ducking", True)) and orig_vol > 0.05

    pass1_stats = None
    if not loudnorm_bypassed:
        pass1_stats = _measure_loudnorm_pass1(
            section_path,
            trim_offset=trim_offset,
            clip_duration=effective_dur,
            orig_vol=orig_vol,
            keep_segments=keep_segments,
            music_file=music_file,
            music_vol=music_vol,
            ducking=ducking,
            target_lufs=target_lufs,
            ffmpeg_bin=ffmpeg_bin,
        )

    # Stage 7: Full Filtergraph + Watermark + Encode
    if keep_segments:
        parts = [
            *build_video_keep_segments_filter(trim_offset, keep_segments, out_label="[v_trim]"),
            layout_built["filter_complex"],
        ]
    else:
        parts = [
            f"[0:v]trim=start={trim_offset:.3f}:duration={effective_dur:.3f},setpts=PTS-STARTPTS[v_trim]",
            layout_built["filter_complex"],
        ]

    cur_v = "[v_layout]"
    if ass_path is not None and ass_path.is_file():
        esc_ass = escape_ffmpeg_filter_path(ass_path)
        if FONTS_DIR.is_dir():
            parts.append(f"{cur_v}ass='{esc_ass}':fontsdir='{escape_ffmpeg_filter_path(FONTS_DIR)}'[v_sub]")
        else:
            parts.append(f"{cur_v}ass='{esc_ass}'[v_sub]")
        cur_v = "[v_sub]"

    extra_inputs: list[str] = []
    next_idx = 1
    wm_raw = str(wm_cfg.get("path") or "").strip()
    if bool(wm_cfg.get("enabled")) and wm_raw and Path(wm_raw).is_file():
        wm_idx = next_idx
        next_idx += 1
        extra_inputs += ["-i", wm_raw]
        wm_op = max(0.10, min(1.0, float(wm_cfg.get("opacity", 0.85))))
        wm_pos = str(wm_cfg.get("position", "top_right"))
        if wm_pos == "full_canvas":
            parts.append(f"[{wm_idx}:v]scale={target_w}:{target_h}:flags=lanczos,format=rgba,colorchannelmixer=aa={wm_op:.2f}[wm_scaled]")
            parts.append(f"{cur_v}[wm_scaled]overlay=0:0:format=auto[v_out]")
        else:
            wm_w = max(32, (int(round(target_w * float(wm_cfg.get("scale", 0.16)))) // 2) * 2)
            pos_expr = _watermark_overlay_expr(wm_pos, target_w, target_h)
            parts.append(f"[{wm_idx}:v]scale={wm_w}:-1:flags=lanczos,format=rgba,colorchannelmixer=aa={wm_op:.2f}[wm_scaled]")
            parts.append(f"{cur_v}[wm_scaled]overlay={pos_expr}:format=auto[v_out]")
        cur_v = "[v_out]"

    music_idx: int | None = None
    if music_file is not None and music_vol > 0.0:
        music_idx = next_idx
        next_idx += 1
        extra_inputs += ["-stream_loop", "-1", "-i", str(music_file)]

    parts.extend(
        _build_audio_mix_parts(
            trim_offset=trim_offset,
            clip_duration=effective_dur,
            orig_vol=orig_vol,
            keep_segments=keep_segments,
            music_input_idx=music_idx,
            music_vol=music_vol,
            ducking=ducking,
            out_label="[a_mixed]",
        )
    )
    if not loudnorm_bypassed and pass1_stats and pass1_stats.get("linear_ready"):
        parts.append(
            f"[a_mixed]loudnorm=I={target_lufs:.1f}:TP={LOUDNORM_TRUE_PEAK_DB:.1f}:LRA={LOUDNORM_LRA:.1f}"
            f":measured_I={pass1_stats['input_i']}:measured_TP={pass1_stats['input_tp']}"
            f":measured_LRA={pass1_stats['input_lra']}:measured_thresh={pass1_stats['input_thresh']}"
            f":offset={pass1_stats['target_offset']}:linear=true,aresample=48000[a_out]"
        )
    else:
        parts.append("[a_mixed]aresample=48000[a_out]")

    staging_dir = work_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_mp4 = staging_dir / f"{clip_slug}.mp4"
    script_path = staging_dir / f".filter_{clip_slug}_{os.getpid()}_{uuid.uuid4().hex[:6]}.txt"
    script_path.write_text(";\n".join(parts), encoding="utf-8")

    req_encoder = str(video_cfg.get("encoder", "libx264"))
    crf = int(video_cfg.get("crf", 20))
    preset = str(video_cfg.get("preset", "veryfast"))
    encoder_used = req_encoder
    amf_fallback = False

    try:
        def _encode_cmd(enc: str) -> list[str]:
            return [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(section_path), *extra_inputs,
                "-filter_complex_script", str(script_path),
                "-map", cur_v, "-map", "[a_out]",
                *_video_encoder_args(enc, crf, preset, target_fps),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart",
                str(staging_mp4),
            ]

        with prevent_windows_sleep():
            if req_encoder == "h264_amf":
                staging_mp4.unlink(missing_ok=True)
                rc, err = _run_ffmpeg_draining(_encode_cmd("h264_amf"), timeout=ENCODE_TIMEOUT_SEC)
                if rc != 0 or not staging_mp4.is_file() or staging_mp4.stat().st_size <= MIN_VALID_VIDEO_BYTES:
                    logger.warning("h264_amf gagal (%s); fallback otomatis ke libx264.", err[-200:])
                    amf_fallback = True
                    encoder_used = "libx264"
                    staging_mp4.unlink(missing_ok=True)
                    rc, err = _run_ffmpeg_draining(_encode_cmd("libx264"), timeout=ENCODE_TIMEOUT_SEC)
                    if rc != 0 or not staging_mp4.is_file() or staging_mp4.stat().st_size <= MIN_VALID_VIDEO_BYTES:
                        raise RenderError(f"Encode fallback libx264 gagal (exit {rc}): {err[-300:]}")
            else:
                staging_mp4.unlink(missing_ok=True)
                rc, err = _run_ffmpeg_draining(_encode_cmd("libx264"), timeout=ENCODE_TIMEOUT_SEC)
                if rc != 0 or not staging_mp4.is_file() or staging_mp4.stat().st_size <= MIN_VALID_VIDEO_BYTES:
                    raise RenderError(f"Encode libx264 gagal (exit {rc}): {err[-300:]}")
    finally:
        script_path.unlink(missing_ok=True)

    day_str = datetime.now().strftime("%Y-%m-%d")
    camp_slug = slugify(cfg.get("name") or "default", max_len=48)
    out_dir = OUTPUT_DIR / camp_slug / day_str / clip_slug
    out_dir.mkdir(parents=True, exist_ok=True)
    final_mp4 = out_dir / f"{clip_slug}.mp4"

    # Optional viral 3-second VO hook intro card + timed SFX cues
    vo_hook = clip_spec.get("vo_hook")
    thumb_out: Path | None = None
    if isinstance(vo_hook, dict) and vo_hook.get("text"):
        from engine.viral_hook import build_vo_hook_intro, concat_intro_with_body_and_sfx

        intro_info = build_vo_hook_intro(
            section_path=section_path,
            trim_offset=trim_offset,
            clip_duration=raw_clip_dur,
            vo_hook=vo_hook,
            campaign_cfg=cfg,
            work_dir=work_dir,
            clip_slug=clip_slug,
            target_w=target_w,
            target_h=target_h,
            target_fps=target_fps,
        )
        merged_staging = staging_dir / f"{clip_slug}_with_hook.mp4"
        concat_intro_with_body_and_sfx(
            intro_mp4=intro_info["intro_mp4"],
            body_mp4=staging_mp4,
            out_mp4=merged_staging,
            intro_duration=float(intro_info["intro_duration"]),
            sfx_events=vo_hook.get("sfx_events"),
            target_fps=target_fps,
            crf=crf,
            preset=preset,
            target_lufs=target_lufs,
        )
        staging_mp4.unlink(missing_ok=True)
        staging_mp4 = merged_staging
        # Save intro card as upload-ready thumbnail.jpg alongside clip
        thumb_out = out_dir / "thumbnail.jpg"
        from PIL import Image
        Image.open(intro_info["card_png"]).convert("RGB").save(thumb_out, quality=92)

    tmp_dest = out_dir / f".{clip_slug}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp.mp4"
    try:
        shutil.copy2(staging_mp4, tmp_dest)
        os.replace(tmp_dest, final_mp4)
    finally:
        tmp_dest.unlink(missing_ok=True)
    staging_mp4.unlink(missing_ok=True)

    # Stage 8: Automated QC & meta.txt
    transcript_txt = " ".join(str(w.get("word") or "") for w in words)
    meta_path = out_dir / "meta.txt"
    qc_report = run_qc_and_write_meta(
        final_mp4,
        meta_path,
        cfg,
        {**clip_spec, "slug": clip_slug, "title": title},
        transcript_text=transcript_txt,
        render_info={
            "loudnorm_bypassed": loudnorm_bypassed,
            "encoder_used": encoder_used,
            "amf_fallback": amf_fallback,
        },
    )

    return {
        "slug": clip_slug,
        "title": title,
        "output_mp4": str(final_mp4),
        "meta_txt": str(meta_path),
        "thumbnail": str(thumb_out) if thumb_out else None,
        "encoder_requested": req_encoder,
        "encoder_used": encoder_used,
        "amf_fallback": amf_fallback,
        "jumpcut": {
            "applied": bool(jc_plan.get("applied")),
            "removed_sec": jc_plan.get("removed_sec", 0.0),
            "cut_count": jc_plan.get("cut_count", 0),
        },
        "qc": qc_report,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def load_campaign_from_dict(base_cfg: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    from engine.config import _validate_campaign, apply_overrides

    merged = deep_merge(base_cfg, {})
    return _validate_campaign(apply_overrides(merged, overrides))


def render_plan(
    *,
    source_id: str,
    campaign_path: str | Path | None,
    plan_path: Path,
    overrides: list[str] | None = None,
    video_override: str | None = None,
    clip_filter: str | None = None,
    transcribe_backend: str = "auto",
    whisper_model: str = "small",
) -> dict[str, Any]:
    """Render all clips (or one filtered clip) from plan.json against campaign YAML + overrides."""
    if not plan_path.is_file():
        raise RenderError(f"File plan.json tidak ditemukan: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    clips = list(plan.get("clips") or [])
    if not clips:
        raise RenderError("plan.json tidak memiliki daftar 'clips'.")

    if clip_filter:
        target_slug = slugify(clip_filter, max_len=48)
        clips = [
            c for c in clips
            if slugify(str(c.get("slug") or c.get("title") or ""), max_len=48) == target_slug
            or str(c.get("slug") or "") == clip_filter
        ]
        if not clips:
            raise RenderError(f"Clip '{clip_filter}' tidak ditemukan di plan.json.")

    src = load_source(source_id)
    attach_target = video_override or plan.get("video")
    if src.get("mode") == "transcript_only" or video_override:
        if not attach_target:
            raise RenderError("Source bertipe transcript_only; sertakan --video atau field 'video' di plan.json untuk render.")
        src = attach_video_to_source(source_id, str(attach_target))

    campaign_cfg = load_campaign(campaign_path, overrides=overrides)
    tr_doc = load_transcript(source_id) or {}
    pass1_segments = list(tr_doc.get("segments") or [])

    results: list[dict[str, Any]] = []
    for clip_spec in clips:
        results.append(
            render_single_clip(
                source_id=source_id,
                src=src,
                campaign_cfg=campaign_cfg,
                clip_spec=clip_spec,
                pass1_segments=pass1_segments,
                transcribe_backend=transcribe_backend,
                whisper_model=whisper_model,
            )
        )

    return {
        "source_id": source_id,
        "campaign": campaign_cfg.get("name"),
        "rendered_count": len(results),
        "all_qc_passed": all(r["qc"]["passed"] for r in results),
        "clips": results,
    }
