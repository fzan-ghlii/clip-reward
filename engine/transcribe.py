from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable
import uuid

import httpx
from youtube_transcript_api import YouTubeTranscriptApi
import yt_dlp

from engine.config import WORK_DIR, get_secret_env

logger = logging.getLogger("clip_engine")

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_GROQ_FILE_BYTES = 24 * 1024 * 1024
DEFAULT_CHUNK_SECONDS = 1500.0
DEFAULT_OVERLAP_SECONDS = 1.5
LOCAL_WHISPER_COMPUTE = "int8"

_TIMESTAMP_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?"
)
_SRT_ARROW_RE = re.compile(
    r"((?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*((?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})"
)
_TXT_TS_LINE_RE = re.compile(
    r"^\s*(?:\[|\()?\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s*(?:\]|\))?\s*[-:|]?\s*(.+)$"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class TranscribeError(RuntimeError):
    """Raised when transcription or transcript import fails."""


def _clean_lang(raw: str | None) -> str:
    base = (raw or "").strip().lower().split("-")[0]
    return "id" if base == "in" else base


def _parse_timestamp_sec(raw: str) -> float:
    m = _TIMESTAMP_RE.search(raw.strip())
    if not m:
        raise ValueError(f"Timestamp tidak valid: {raw!r}")
    hrs = int(m.group(1) or 0)
    mins = int(m.group(2))
    secs = int(m.group(3))
    ms_raw = (m.group(4) or "0").ljust(3, "0")[:3]
    ms = int(ms_raw)
    return round(hrs * 3600 + mins * 60 + secs + ms / 1000.0, 3)


def _clean_cue_text(text: str) -> str:
    no_tags = _HTML_TAG_RE.sub("", html.unescape(text))
    return " ".join(no_tags.split()).strip()


def parse_srt_or_vtt(raw_text: str) -> list[dict[str, Any]]:
    """Parse SRT or WebVTT subtitles into [{start, end, text}]."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n+", text.strip())
    segments: list[dict[str, Any]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        arrow_idx = next((i for i, ln in enumerate(lines) if _SRT_ARROW_RE.search(ln)), None)
        if arrow_idx is None:
            continue
        m = _SRT_ARROW_RE.search(lines[arrow_idx])
        if not m:
            continue
        start = _parse_timestamp_sec(m.group(1))
        end = max(start + 0.1, _parse_timestamp_sec(m.group(2)))
        body = _clean_cue_text(" ".join(lines[arrow_idx + 1 :]))
        if not body:
            continue
        segments.append({"start": round(start, 3), "end": round(end, 3), "text": body})
    return segments


def parse_txt_transcript(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Parse timestamped or plain-prose .txt transcript; returns (segments, has_timestamps)."""
    lines = [ln.strip() for ln in raw_text.lstrip("\ufeff").splitlines() if ln.strip()]
    ts_entries: list[tuple[float, str]] = []
    for ln in lines:
        m = _TXT_TS_LINE_RE.match(ln)
        if m:
            try:
                ts = _parse_timestamp_sec(m.group(1))
                body = _clean_cue_text(m.group(2))
                if body:
                    ts_entries.append((ts, body))
            except ValueError:
                pass

    if ts_entries and len(ts_entries) >= max(1, len(lines) // 3):
        segments: list[dict[str, Any]] = []
        for idx, (st, body) in enumerate(ts_entries):
            if idx + 1 < len(ts_entries) and ts_entries[idx + 1][0] > st + 0.1:
                en = ts_entries[idx + 1][0]
            else:
                en = st + max(2.0, min(8.0, len(body.split()) * 0.45))
            segments.append({"start": round(st, 3), "end": round(en, 3), "text": body})
        return segments, True

    # Plain prose transcript (useful for topic screening before video processing).
    segments = [
        {"start": 0.0, "end": 0.0, "text": _clean_cue_text(ln)}
        for ln in lines
        if _clean_cue_text(ln)
    ]
    return segments, False


def parse_json_transcript(raw_text: str) -> list[dict[str, Any]]:
    parsed = json.loads(raw_text)
    raw_items = parsed.get("segments") if isinstance(parsed, dict) else parsed
    if not isinstance(raw_items, list):
        raise TranscribeError("Format JSON transkrip tidak valid.")
    segments: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = _clean_cue_text(str(item.get("text") if "text" in item else item.get("teks", "")))
        if not text:
            continue
        start = float(item.get("start") if "start" in item else item.get("mulai", 0.0))
        end = float(item.get("end") if "end" in item else item.get("selesai", start + 0.5))
        segments.append(
            {
                "start": round(max(0.0, start), 3),
                "end": round(max(start, end), 3),
                "text": text,
            }
        )
    return segments


def _transcript_path(source_id: str) -> Path:
    return WORK_DIR / source_id / "transcript.json"


def load_transcript(source_id: str) -> dict[str, Any] | None:
    path = _transcript_path(source_id)
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_transcript(
    source_id: str,
    *,
    language: str,
    backend: str,
    segments: list[dict[str, Any]],
    has_timestamps: bool = True,
) -> Path:
    target = _transcript_path(source_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_id": source_id,
        "language": language,
        "backend": backend,
        "has_timestamps": bool(has_timestamps),
        "segment_count": len(segments),
        "segments": segments,
    }
    tmp = target.parent / f".transcript.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp.json"
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def import_transcript_file(
    file_path: Path,
    source_id: str,
    *,
    lang: str | None = None,
) -> dict[str, Any]:
    """Import .srt, .vtt, .txt, or .json transcript into work/<source_id>/transcript.json."""
    if not file_path.is_file():
        raise TranscribeError(f"File transkrip tidak ditemukan: {file_path}")
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    ext = file_path.suffix.lower()
    has_ts = True
    if ext in (".srt", ".vtt"):
        segments = parse_srt_or_vtt(raw)
    elif ext == ".json":
        segments = parse_json_transcript(raw)
    elif ext == ".txt":
        segments, has_ts = parse_txt_transcript(raw)
    else:
        raise TranscribeError(f"Ekstensi file transkrip tidak didukung: {ext}")

    if not segments:
        raise TranscribeError(f"Transkrip kosong atau tidak dapat diparse: {file_path}")

    language = _clean_lang(lang) or "en"
    out_path = save_transcript(
        source_id,
        language=language,
        backend=f"import:{ext.lstrip('.')}",
        segments=segments,
        has_timestamps=has_ts,
    )
    return {
        "source_id": source_id,
        "transcript_path": str(out_path),
        "language": language,
        "backend": f"import:{ext.lstrip('.')}",
        "has_timestamps": has_ts,
        "segment_count": len(segments),
    }


def _probe_audio_duration(audio_path: Path) -> float:
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return max(0.0, float(proc.stdout.strip()))
            except ValueError:
                pass
    return 0.0


def _compute_chunk_windows(
    total_duration: float,
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
    overlap_seconds: float = DEFAULT_OVERLAP_SECONDS,
) -> list[tuple[float, float]]:
    if total_duration <= 0:
        return [(0.0, chunk_seconds)]
    if total_duration <= chunk_seconds:
        return [(0.0, round(total_duration, 3))]
    stride = chunk_seconds - overlap_seconds
    windows: list[tuple[float, float]] = []
    offset = 0.0
    while offset < total_duration:
        length = min(chunk_seconds, round(total_duration - offset, 3))
        windows.append((round(offset, 3), round(length, 3)))
        if offset + length >= total_duration:
            break
        offset = round(offset + stride, 3)
        if total_duration - offset <= overlap_seconds:
            break
    return windows


def _slice_audio_chunks(audio_path: Path, output_dir: Path) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = _probe_audio_duration(audio_path)
    windows = _compute_chunk_windows(duration)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise TranscribeError("FFmpeg tidak ditemukan di PATH.")

    chunks: list[dict[str, Any]] = []
    for idx, (offset, length) in enumerate(windows):
        chunk_path = output_dir / f"chunk_{idx:03d}.mp3"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{offset:.3f}",
                "-t",
                f"{length:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "48k",
                str(chunk_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
        if proc.returncode != 0 or not chunk_path.is_file() or chunk_path.stat().st_size == 0:
            raise TranscribeError(f"FFmpeg gagal memotong chunk {idx}: {(proc.stderr or '').strip()}")
        size_bytes = chunk_path.stat().st_size
        if size_bytes > MAX_GROQ_FILE_BYTES:
            raise TranscribeError(f"Chunk {idx} melebihi batas 24 MB ({size_bytes} bytes)")
        chunks.append({"index": idx, "path": chunk_path, "offset": offset, "duration": length})
    return chunks


def _norm_compare(text: str) -> str:
    return re.sub(r"[^\w]", "", text.lower())


def _merge_chunk_segments(chunk_results: list[tuple[float, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for chunk_idx, (chunk_offset, raw_segments) in enumerate(chunk_results):
        for seg in raw_segments:
            text = _clean_cue_text(str(seg.get("text") or ""))
            if not text:
                continue
            rel_s = max(0.0, float(seg.get("start", 0.0)))
            rel_e = float(seg.get("end", rel_s + 0.5))
            g_start = round(chunk_offset + rel_s, 3)
            g_end = round(max(g_start + 0.1, chunk_offset + rel_e), 3)

            if chunk_idx > 0 and merged:
                last = merged[-1]
                if g_end <= last["end"] + 0.25:
                    continue
                if g_start < last["end"] + 0.25:
                    norm_new = _norm_compare(text)
                    norm_last = _norm_compare(last["text"])
                    if norm_new and (norm_new == norm_last or norm_new in norm_last):
                        continue
                    g_start = round(max(g_start, last["end"]), 3)
                    if g_end - g_start < 0.15:
                        continue

            if merged and g_start < merged[-1]["end"]:
                g_start = merged[-1]["end"]
                g_end = round(max(g_start + 0.1, g_end), 3)

            merged.append({"start": g_start, "end": g_end, "text": text})
    return merged


def _groq_post_with_retry(
    file_path: Path,
    *,
    api_key: str,
    mime_type: str,
    language: str | None,
    word_level: bool = False,
    http_post: Callable[..., Any] = httpx.post,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    data: dict[str, Any] = {
        "model": GROQ_WHISPER_MODEL,
        "response_format": "verbose_json",
        "temperature": "0",
    }
    if language:
        data["language"] = language
    if word_level:
        data["timestamp_granularities[]"] = ["word", "segment"]

    payload_bytes = file_path.read_bytes()
    for attempt in range(3):
        files = {"file": (file_path.name, payload_bytes, mime_type)}
        resp = http_post(
            GROQ_TRANSCRIPTION_URL,
            headers=headers,
            data=data,
            files=files,
            timeout=120.0,
        )
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429 and attempt < 2:
            ra = resp.headers.get("retry-after") if hasattr(resp, "headers") else None
            delay = min(30.0, max(1.0, float(ra))) if ra and ra.replace(".", "", 1).isdigit() else 2.0 * (2**attempt)
            sleep_fn(delay)
            continue
        if resp.status_code >= 500 and attempt < 1:
            sleep_fn(1.5)
            continue
        raise TranscribeError(f"Groq Whisper gagal (HTTP {resp.status_code}): {resp.text[:200]}")
    raise TranscribeError("Groq Whisper gagal setelah retry.")


_LOCAL_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def _load_whisper_model(model_size: str = "small", compute_type: str = LOCAL_WHISPER_COMPUTE) -> Any:
    key = (model_size, compute_type)
    if key in _LOCAL_MODEL_CACHE:
        return _LOCAL_MODEL_CACHE[key]
    from faster_whisper import WhisperModel

    threads = min(6, max(4, (os.cpu_count() or 8) // 2))
    try:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=threads,
            local_files_only=True,
        )
    except Exception:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=threads,
            local_files_only=False,
        )
    _LOCAL_MODEL_CACHE[key] = model
    return model


def _fetch_youtube_captions(video_id: str, lang: str | None = None, cookies_path: Path | None = None) -> tuple[list[dict[str, Any]], str]:
    target = _clean_lang(lang)
    try:
        api = YouTubeTranscriptApi()
        tracks = list(api.list(video_id)) if hasattr(api, "list") else list(YouTubeTranscriptApi.list_transcripts(video_id))
        ordered = sorted(
            tracks,
            key=lambda t: (
                0 if target and _clean_lang(getattr(t, "language_code", "")) == target else 1,
                1 if getattr(t, "is_generated", False) else 0,
            ),
        )
        for tr in ordered:
            code = _clean_lang(getattr(tr, "language_code", ""))
            if target and code != target:
                continue
            raw = tr.fetch()
            items = raw.to_raw_data() if hasattr(raw, "to_raw_data") else list(raw)
            segs: list[dict[str, Any]] = []
            for it in items:
                txt = _clean_cue_text(str(it.get("text") if isinstance(it, dict) else getattr(it, "text", "")))
                if not txt:
                    continue
                st = float(it.get("start") if isinstance(it, dict) else getattr(it, "start", 0.0))
                dur = max(0.1, float(it.get("duration") if isinstance(it, dict) else getattr(it, "duration", 0.5)))
                segs.append({"start": round(st, 3), "end": round(st + dur, 3), "text": txt})
            if segs:
                return segs, code or target or "en"
    except Exception:
        pass

    # Fallback: yt-dlp json3 captions (excluding auto-translated tlang= URLs).
    opts: dict[str, Any] = {"skip_download": True, "quiet": True, "no_warnings": True, "nocheckcertificate": True}
    if cookies_path and cookies_path.is_file():
        opts["cookiefile"] = str(cookies_path)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False) or {}
        for src_dict in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
            if not isinstance(src_dict, dict):
                continue
            keys = [k for k in src_dict if not target or _clean_lang(k) == target]
            for k in keys:
                for fmt in (src_dict.get(k) or []):
                    url = str(fmt.get("url") or "")
                    if fmt.get("ext") != "json3" or not url or "tlang=" in url:
                        continue
                    resp = httpx.get(url, timeout=10.0)
                    if resp.status_code != 200:
                        continue
                    segs = []
                    for ev in (resp.json().get("events") or []):
                        txt = _clean_cue_text("".join(str(s.get("utf8", "")) for s in (ev.get("segs") or [])))
                        if not txt:
                            continue
                        st = float(ev.get("tStartMs", 0)) / 1000.0
                        dur = max(0.1, float(ev.get("dDurationMs", 0)) / 1000.0)
                        segs.append({"start": round(st, 3), "end": round(st + dur, 3), "text": txt})
                    if segs:
                        return segs, _clean_lang(k) or target or "en"
    except Exception:
        pass
    return [], ""


def transcribe_source(
    source_id: str,
    *,
    lang: str | None = None,
    backend: str = "auto",
    model: str = "small",
    import_path: Path | None = None,
) -> dict[str, Any]:
    """Run Pass 1 transcription (or import user transcript) and save work/<source_id>/transcript.json."""
    if import_path is not None:
        return import_transcript_file(import_path, source_id, lang=lang)

    source_file = WORK_DIR / source_id / "source.json"
    if not source_file.is_file():
        raise TranscribeError(f"Source '{source_id}' belum di-ingest (tidak ada {source_file}).")
    src = json.loads(source_file.read_text(encoding="utf-8"))
    mode = src.get("mode")

    if mode == "transcript_only":
        existing = load_transcript(source_id)
        if existing:
            return {
                "source_id": source_id,
                "transcript_path": str(_transcript_path(source_id)),
                "language": existing.get("language", lang or "en"),
                "backend": existing.get("backend", "import"),
                "has_timestamps": existing.get("has_timestamps", True),
                "segment_count": existing.get("segment_count", 0),
            }
        raise TranscribeError(f"Source '{source_id}' bertipe transcript_only tapi transcript.json belum ada.")

    lang_hint = _clean_lang(lang or src.get("language")) or None

    # YouTube caption fast path (zero video/audio download)
    if mode == "youtube" and backend == "auto" and src.get("video_id"):
        cookies_raw = src.get("cookies_path")
        cookies = Path(cookies_raw) if cookies_raw else None
        segs, det_lang = _fetch_youtube_captions(str(src["video_id"]), lang=lang_hint, cookies_path=cookies)
        if segs:
            out_p = save_transcript(source_id, language=det_lang, backend="youtube_caption", segments=segs)
            return {
                "source_id": source_id,
                "transcript_path": str(out_p),
                "language": det_lang,
                "backend": "youtube_caption",
                "has_timestamps": True,
                "segment_count": len(segs),
            }

    # Ensure audio file is available for Whisper
    from engine.ingest import ensure_source_audio

    audio_path = ensure_source_audio(source_id)
    groq_key = get_secret_env("GROQ_API_KEY")

    if backend in ("auto", "groq"):
        if groq_key:
            chunks_dir = WORK_DIR / source_id / ".groq_chunks"
            try:
                chunks = _slice_audio_chunks(audio_path, chunks_dir)
                results: list[tuple[float, list[dict[str, Any]]]] = []
                det_lang = lang_hint or "en"
                for ch in chunks:
                    payload = _groq_post_with_retry(
                        ch["path"],
                        api_key=groq_key,
                        mime_type="audio/mpeg",
                        language=lang_hint,
                    )
                    if payload.get("language"):
                        det_lang = _clean_lang(payload["language"]) or det_lang
                    results.append((ch["offset"], list(payload.get("segments") or [])))
                merged = _merge_chunk_segments(results)
                if merged:
                    out_p = save_transcript(source_id, language=det_lang, backend="groq", segments=merged)
                    return {
                        "source_id": source_id,
                        "transcript_path": str(out_p),
                        "language": det_lang,
                        "backend": "groq",
                        "has_timestamps": True,
                        "segment_count": len(merged),
                    }
            except Exception as exc:
                if backend == "groq":
                    raise TranscribeError(f"Groq transcription gagal: {exc}") from exc
                logger.warning("Groq Pass 1 gagal (%s), fallback ke faster-whisper lokal.", exc)
            finally:
                shutil.rmtree(chunks_dir, ignore_errors=True)
        elif backend == "groq":
            raise TranscribeError("GROQ_API_KEY belum diatur untuk backend=groq.")

    # Local faster-whisper int8 CPU
    fw_model = _load_whisper_model(model_size=model, compute_type=LOCAL_WHISPER_COMPUTE)
    raw_iter, info = fw_model.transcribe(
        str(audio_path),
        language=lang_hint if lang_hint in ("id", "en") else None,
        vad_filter=True,
        beam_size=1,
    )
    segs = []
    for seg in raw_iter:
        txt = _clean_cue_text(str(getattr(seg, "text", "")))
        if not txt:
            continue
        st = max(0.0, float(getattr(seg, "start", 0.0)))
        en = max(st + 0.1, float(getattr(seg, "end", st + 0.5)))
        segs.append({"start": round(st, 3), "end": round(en, 3), "text": txt})
    if not segs:
        raise TranscribeError("faster-whisper lokal menghasilkan transkrip kosong.")

    det_lang = _clean_lang(getattr(info, "language", None)) or lang_hint or "en"
    out_p = save_transcript(source_id, language=det_lang, backend=f"local:{model}", segments=segs)
    return {
        "source_id": source_id,
        "transcript_path": str(out_p),
        "language": det_lang,
        "backend": f"local:{model}",
        "has_timestamps": True,
        "segment_count": len(segs),
    }


def _slice_clip_wav(section_path: Path, trim_offset: float, clip_duration: float, out_wav: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise TranscribeError("FFmpeg tidak ditemukan di PATH.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, trim_offset):.3f}",
            "-t",
            f"{clip_duration:.3f}",
            "-i",
            str(section_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise TranscribeError(f"Gagal mengekstrak audio klip WAV: {(proc.stderr or '').strip()}")
    return out_wav


def interpolate_words_from_segments(
    segments: list[dict[str, Any]],
    clip_start_abs: float,
    clip_end_abs: float,
) -> list[dict[str, Any]]:
    """Fallback Tier 3: character-weighted word interpolation from Pass 1 segments."""
    overlapping = [
        s
        for s in segments
        if float(s.get("end", 0.0)) > clip_start_abs + 0.02
        and float(s.get("start", 0.0)) < clip_end_abs - 0.02
    ]
    overlapping.sort(key=lambda s: float(s.get("start", 0.0)))
    words: list[dict[str, Any]] = []
    for seg in overlapping:
        tokens = [t for t in str(seg.get("text") or "").split() if t]
        if not tokens:
            continue
        s0 = max(clip_start_abs, float(seg["start"]))
        s1 = min(clip_end_abs, float(seg["end"]))
        span = s1 - s0
        if span <= 0.04:
            continue
        weights = [max(1, len(re.sub(r"[^\w]", "", tok))) + 1 for tok in tokens]
        total_w = float(sum(weights))
        cursor = s0 - clip_start_abs
        for tok, wt in zip(tokens, weights):
            dur = span * (wt / total_w)
            words.append(
                {
                    "word": tok,
                    "start": round(cursor, 3),
                    "end": round(cursor + dur, 3),
                    "confidence": 0.35,
                }
            )
            cursor += dur
    return words


def _normalize_words(raw_words: list[dict[str, Any]], clip_duration: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    prev_s = 0.0
    for w in raw_words:
        token = " ".join(str(w.get("word") or w.get("kata") or "").split())
        if not token:
            continue
        st = max(0.0, min(clip_duration, float(w.get("start", w.get("rel_mulai", 0.0)))))
        if st < prev_s:
            st = prev_s
        en = max(st + 0.03, float(w.get("end", w.get("rel_selesai", st + 0.1))))
        if en > clip_duration:
            en = clip_duration
            if en < st:
                st = max(0.0, en - 0.03)
        conf = round(min(1.0, max(0.0, float(w.get("confidence", 0.85)))), 3)
        st = round(st, 3)
        en = round(max(st, en), 3)
        prev_s = st
        out.append({"word": token, "start": st, "end": en, "confidence": conf})
    return out


def transcribe_clip_words(
    section_path: Path,
    trim_offset: float,
    clip_duration: float,
    *,
    work_dir: Path,
    clip_slug: str,
    lang: str | None = None,
    backend: str = "auto",
    model: str = "small",
    pass1_segments: list[dict[str, Any]] | None = None,
    clip_start_abs: float = 0.0,
    clip_end_abs: float = 0.0,
    force: bool = False,
) -> dict[str, Any]:
    """Pass 2 word-level transcription on the short 20-90s clip window with caching and fallback."""
    words_dir = work_dir / "words"
    words_dir.mkdir(parents=True, exist_ok=True)
    cache_path = words_dir / f"{clip_slug}.json"
    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                abs(float(cached.get("clip_start_abs", -1)) - clip_start_abs) <= 0.05
                and abs(float(cached.get("clip_end_abs", -1)) - clip_end_abs) <= 0.05
                and isinstance(cached.get("words"), list)
                and cached["words"]
            ):
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    lang_hint = _clean_lang(lang) or None
    tmp_wav = words_dir / f".{clip_slug}_{os.getpid()}_{uuid.uuid4().hex[:6]}.wav"
    raw_words: list[dict[str, Any]] = []
    used_backend = ""
    warning: str | None = None
    notes: list[str] = []

    try:
        _slice_clip_wav(section_path, trim_offset, clip_duration, tmp_wav)
        groq_key = get_secret_env("GROQ_API_KEY")

        if backend in ("auto", "groq") and groq_key:
            try:
                payload = _groq_post_with_retry(
                    tmp_wav,
                    api_key=groq_key,
                    mime_type="audio/wav",
                    language=lang_hint,
                    word_level=True,
                )
                for w in (payload.get("words") or []):
                    tok = str(w.get("word") or "").strip()
                    if not tok:
                        continue
                    s = float(w.get("start", 0.0))
                    e = float(w.get("end", s + 0.1))
                    prob = w.get("probability")
                    conf = float(prob) if isinstance(prob, (int, float)) and not math.isnan(prob) else 0.9
                    raw_words.append({"word": tok, "start": s, "end": e, "confidence": conf})
                if raw_words:
                    used_backend = "groq"
            except Exception as exc:
                notes.append(f"groq: {exc}")

        if not raw_words and backend in ("auto", "local"):
            try:
                fw_model = _load_whisper_model(model_size=model, compute_type=LOCAL_WHISPER_COMPUTE)
                seg_iter, _ = fw_model.transcribe(
                    str(tmp_wav),
                    language=lang_hint if lang_hint in ("id", "en") else None,
                    word_timestamps=True,
                    vad_filter=True,
                    beam_size=1,
                )
                for seg in seg_iter:
                    for w in (getattr(seg, "words", None) or []):
                        tok = str(getattr(w, "word", "")).strip()
                        if not tok:
                            continue
                        prob = getattr(w, "probability", None)
                        conf = float(prob) if isinstance(prob, (int, float)) and not math.isnan(prob) else 0.8
                        raw_words.append(
                            {
                                "word": tok,
                                "start": float(getattr(w, "start", 0.0)),
                                "end": float(getattr(w, "end", 0.1)),
                                "confidence": conf,
                            }
                        )
                if raw_words:
                    used_backend = f"local:{model}"
            except Exception as exc:
                notes.append(f"local: {exc}")

        if not raw_words and pass1_segments:
            raw_words = interpolate_words_from_segments(pass1_segments, clip_start_abs, clip_end_abs)
            if raw_words:
                used_backend = "interpolated"
                warning = (
                    "Word-level memakai interpolasi dari transkrip Pass 1 karena Groq/Whisper "
                    "tidak menghasilkan kata (mis. audio non-speech atau offline)."
                )
    finally:
        tmp_wav.unlink(missing_ok=True)

    normalized = _normalize_words(raw_words, clip_duration)
    result = {
        "clip_slug": clip_slug,
        "clip_start_abs": round(clip_start_abs, 3),
        "clip_end_abs": round(clip_end_abs, 3),
        "duration_sec": round(clip_duration, 3),
        "backend": used_backend or "none",
        "warning": warning,
        "notes": notes,
        "word_count": len(normalized),
        "words": normalized,
    }
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
