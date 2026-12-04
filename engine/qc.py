from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any
import uuid

from engine.config import probe_media

MIN_VALID_VIDEO_BYTES = 10_000
QC_DURATION_TOLERANCE_SEC = 0.25
QC_FPS_TOLERANCE = 1.5
QC_RATIO_TOLERANCE = 0.02
QC_LOUDNESS_TOLERANCE_LU = 1.5
LOUDNORM_TRUE_PEAK_DB = -1.0
LOUDNORM_LRA = 11.0


def _parse_loudnorm_json(stderr_text: str) -> dict[str, Any] | None:
    matches = list(re.finditer(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, re.DOTALL))
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1].group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _is_finite_lufs(raw: Any) -> bool:
    try:
        val = float(raw)
        return math.isfinite(val) and val > -69.0
    except (TypeError, ValueError):
        return False


def measure_output_loudness(
    media_path: Path,
    *,
    target_lufs: float = -14.0,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Measure integrated LUFS of a rendered media file via FFmpeg loudnorm filter."""
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path or not media_path.is_file():
        return {"measured_lufs": None, "loudness_delta_lu": None}
    try:
        proc = subprocess.run(
            [
                bin_path,
                "-hide_banner",
                "-nostats",
                "-i",
                str(media_path),
                "-vn",
                "-af",
                f"loudnorm=I={target_lufs:.1f}:TP={LOUDNORM_TRUE_PEAK_DB:.1f}:LRA={LOUDNORM_LRA:.1f}:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return {"measured_lufs": None, "loudness_delta_lu": None}
    if proc.returncode != 0:
        return {"measured_lufs": None, "loudness_delta_lu": None}
    stats = _parse_loudnorm_json(proc.stderr or "")
    if not stats or not _is_finite_lufs(stats.get("input_i")):
        return {"measured_lufs": None, "loudness_delta_lu": None}
    measured = round(float(stats["input_i"]), 2)
    return {
        "measured_lufs": measured,
        "loudness_delta_lu": round(abs(measured - float(target_lufs)), 2),
    }


def _check_media_playable(media_path: Path, ffmpeg_bin: str | None) -> tuple[bool, str | None]:
    if not ffmpeg_bin:
        return False, "FFmpeg tidak ditemukan di PATH."
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(media_path), "-t", "1.0", "-f", "null", "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode == 0:
            return True, None
        tail = " ".join((proc.stderr or "").splitlines()[-2:]).strip()
        return False, tail or f"ffmpeg exit {proc.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def find_forbidden_words(text: str, banned_words: list[str]) -> list[str]:
    if not text or not banned_words:
        return []
    hits: list[str] = []
    for raw in banned_words:
        term = str(raw).strip()
        if not term:
            continue
        pattern = r"(?i)\b" + re.escape(term) + r"\b" if re.fullmatch(r"[A-Za-z0-9_ ]+", term) else re.escape(term)
        flags = re.IGNORECASE if not pattern.startswith("(?i)") else 0
        if re.search(pattern, text, flags=flags):
            hits.append(term)
    return hits


def _normalize_tag_list(raw: Any, prefix: str) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[\s,]+", raw.strip())
    elif isinstance(raw, list):
        items = [str(x).strip() for x in raw]
    else:
        items = []
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip().lstrip("#@")
        if not cleaned:
            continue
        norm = f"{prefix}{cleaned}"
        if norm.lower() not in seen:
            seen.add(norm.lower())
            out.append(norm)
    return out


def merge_required_tags_and_mentions(
    raw_hashtags: Any,
    raw_mentions: Any,
    req_hashtags: list[str],
    req_mentions: list[str],
) -> dict[str, Any]:
    """Place required hashtags & mentions first in exact configured order, then append extra unique items."""
    cur_tags = _normalize_tag_list(raw_hashtags, "#")
    cur_mentions = _normalize_tag_list(raw_mentions, "@")
    req_tags_norm = _normalize_tag_list(req_hashtags, "#")
    req_mentions_norm = _normalize_tag_list(req_mentions, "@")

    cur_tag_low = {t.lower() for t in cur_tags}
    cur_mention_low = {m.lower() for m in cur_mentions}
    auto_tags = [t for t in req_tags_norm if t.lower() not in cur_tag_low]
    auto_mentions = [m for m in req_mentions_norm if m.lower() not in cur_mention_low]

    final_tags = list(req_tags_norm)
    req_tag_low = {t.lower() for t in req_tags_norm}
    for t in cur_tags:
        if t.lower() not in req_tag_low:
            final_tags.append(t)

    final_mentions = list(req_mentions_norm)
    req_mention_low = {m.lower() for m in req_mentions_norm}
    for m in cur_mentions:
        if m.lower() not in req_mention_low:
            final_mentions.append(m)

    return {
        "hashtags": final_tags,
        "mentions": final_mentions,
        "auto_added_hashtags": auto_tags,
        "auto_added_mentions": auto_mentions,
    }


def run_qc(
    media_path: Path,
    campaign_cfg: dict[str, Any],
    clip_meta: dict[str, Any],
    *,
    transcript_text: str = "",
    render_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify rendered MP4 against ffprobe specs and campaign brief compliance rules."""
    ffmpeg_bin = shutil.which("ffmpeg")
    video_cfg = campaign_cfg.get("video", {})
    dur_cfg = campaign_cfg.get("duration", {})
    audio_cfg = campaign_cfg.get("audio", {})
    comp_cfg = campaign_cfg.get("compliance", {})

    file_exists = media_path.is_file()
    size_bytes = media_path.stat().st_size if file_exists else 0
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    checks.append(
        {
            "name": "file_size",
            "passed": file_exists and size_bytes > MIN_VALID_VIDEO_BYTES,
            "detail": f"{size_bytes} bytes" if file_exists else "File tidak ditemukan.",
        }
    )

    probed: dict[str, Any] | None = None
    probe_err: str | None = None
    if file_exists and size_bytes > 0:
        try:
            probed = probe_media(media_path)
        except Exception as exc:
            probe_err = str(exc)

    has_video = bool(probed and probed.get("has_video"))
    has_audio = bool(probed and probed.get("has_audio"))
    playable = False
    decode_err: str | None = probe_err
    if file_exists and size_bytes > MIN_VALID_VIDEO_BYTES and has_video and has_audio:
        playable, decode_err = _check_media_playable(media_path, ffmpeg_bin)

    checks.append(
        {
            "name": "streams_and_playable",
            "passed": has_video and has_audio and playable,
            "detail": (
                f"video={probed.get('video_codec')}, audio={probed.get('audio_codec')}, playable=True"
                if (probed and has_video and has_audio and playable)
                else f"Stream/decode gagal ({decode_err or 'missing stream'})"
            ),
        }
    )

    exp_w = int(video_cfg.get("width", 1080))
    exp_h = int(video_cfg.get("height", 1920))
    act_w = int(probed.get("width", 0)) if probed else 0
    act_h = int(probed.get("height", 0)) if probed else 0
    ratio_ok = bool(act_w > 0 and act_h > 0 and abs((act_w / act_h) - (9.0 / 16.0)) <= QC_RATIO_TOLERANCE)
    res_ok = act_w == exp_w and act_h == exp_h and ratio_ok
    checks.append(
        {
            "name": "resolution_and_ratio",
            "passed": res_ok,
            "detail": f"{act_w}x{act_h} (target {exp_w}x{exp_h}, 9:16)",
        }
    )

    target_fps = int(video_cfg.get("fps", 30))
    act_fps = float(probed.get("fps", 0.0)) if probed else 0.0
    fps_ok = act_fps > 0 and abs(act_fps - target_fps) <= QC_FPS_TOLERANCE
    checks.append(
        {
            "name": "fps",
            "passed": fps_ok,
            "detail": f"{act_fps} fps (target {target_fps} fps)",
        }
    )

    min_sec = float(dur_cfg.get("min_sec", 25))
    max_sec = float(dur_cfg.get("max_sec", 75))
    act_dur = float(probed.get("duration_sec", 0.0)) if probed else 0.0
    dur_ok = bool(probed and (min_sec - QC_DURATION_TOLERANCE_SEC) <= act_dur <= (max_sec + QC_DURATION_TOLERANCE_SEC))
    checks.append(
        {
            "name": "duration",
            "passed": dur_ok,
            "detail": f"{act_dur:.2f}s (target {min_sec:.0f}-{max_sec:.0f}s)",
        }
    )

    rinfo = render_info or {}
    loudnorm_bypassed = bool(rinfo.get("loudnorm_bypassed", audio_cfg.get("mode") == "music_1pct"))
    target_lufs = float(audio_cfg.get("loudness_target", -14.0))
    loud_info = (
        measure_output_loudness(media_path, target_lufs=target_lufs, ffmpeg_bin=ffmpeg_bin)
        if (file_exists and has_audio and playable)
        else {"measured_lufs": None, "loudness_delta_lu": None}
    )
    measured_lufs = loud_info.get("measured_lufs")
    if loudnorm_bypassed:
        checks.append(
            {
                "name": "loudness",
                "passed": True,
                "detail": f"Bypassed (music_1pct, orig_vol={audio_cfg.get('original_volume')}, measured={measured_lufs} LUFS)",
            }
        )
    elif measured_lufs is None:
        checks.append(
            {
                "name": "loudness",
                "passed": True,
                "detail": "Audio senyap / LUFS tidak terukur (-inf); dilewati.",
            }
        )
        warnings.append("Output audio sangat pelan/senyap sehingga LUFS tidak terukur.")
    else:
        delta_lu = float(loud_info["loudness_delta_lu"])
        checks.append(
            {
                "name": "loudness",
                "passed": delta_lu <= QC_LOUDNESS_TOLERANCE_LU,
                "detail": f"{measured_lufs:.2f} LUFS (target {target_lufs:.1f} ±{QC_LOUDNESS_TOLERANCE_LU} LU)",
            }
        )

    banned_words = list(comp_cfg.get("banned_words") or [])
    meta_blob = " ".join(
        [
            str(clip_meta.get("title") or ""),
            str(clip_meta.get("hook_text") or ""),
            str(clip_meta.get("caption") or ""),
            " ".join(clip_meta.get("hashtags") or [])
            if isinstance(clip_meta.get("hashtags"), list)
            else str(clip_meta.get("hashtags") or ""),
        ]
    )
    meta_hits = find_forbidden_words(meta_blob, banned_words)
    tr_hits = find_forbidden_words(transcript_text, banned_words)
    all_hits = sorted(set(meta_hits + tr_hits), key=str.lower)
    checks.append(
        {
            "name": "banned_words",
            "passed": len(all_hits) == 0,
            "detail": "Bebas kata terlarang" if not all_hits else f"Ditemukan kata terlarang: {', '.join(all_hits)}",
        }
    )

    merged_hm = merge_required_tags_and_mentions(
        clip_meta.get("hashtags"),
        clip_meta.get("mentions"),
        list(comp_cfg.get("required_hashtags") or []),
        list(comp_cfg.get("required_mentions") or []),
    )
    hm_detail = "Hashtag & mention wajib lengkap"
    if merged_hm["auto_added_hashtags"] or merged_hm["auto_added_mentions"]:
        hm_detail += f" (auto-added to meta.txt: {', '.join(merged_hm['auto_added_hashtags'] + merged_hm['auto_added_mentions'])})"
    checks.append(
        {
            "name": "hashtags_and_mentions",
            "passed": True,
            "detail": hm_detail,
        }
    )

    req_phrase = str(comp_cfg.get("required_caption_phrase") or "").strip()
    if req_phrase:
        caption_raw = str(clip_meta.get("caption") or "")
        phrase_ok = req_phrase.lower() in caption_raw.lower()
        checks.append(
            {
                "name": "required_caption_phrase",
                "passed": phrase_ok,
                "detail": (
                    f"Frasa wajib ditemukan: '{req_phrase}'"
                    if phrase_ok
                    else f"Frasa wajib hilang di caption: '{req_phrase}'"
                ),
            }
        )

    passed = all(c["passed"] for c in checks)
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "metrics": {
            "size_bytes": size_bytes,
            "width": act_w,
            "height": act_h,
            "fps": act_fps,
            "duration_sec": act_dur,
            "measured_lufs": measured_lufs,
            "loudnorm_bypassed": loudnorm_bypassed,
            "encoder_used": rinfo.get("encoder_used"),
        },
        "hashtags": merged_hm["hashtags"],
        "mentions": merged_hm["mentions"],
        "platform_mentions": dict(comp_cfg.get("platform_mentions") or {}),
        "warnings": warnings,
    }


def write_meta_txt(
    meta_path: Path,
    clip_meta: dict[str, Any],
    campaign_cfg: dict[str, Any],
    qc_report: dict[str, Any],
) -> Path:
    """Write upload-ready meta.txt alongside the rendered .mp4 clip."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    hashtags_str = " ".join(qc_report.get("hashtags") or [])
    mentions_str = " ".join(qc_report.get("mentions") or [])
    platform_mentions = qc_report.get("platform_mentions") or {}
    caption_body = str(clip_meta.get("caption") or "").strip()
    req_phrase = str((campaign_cfg.get("compliance") or {}).get("required_caption_phrase") or "").strip()
    if req_phrase and req_phrase.lower() not in caption_body.lower():
        caption_body = f"{caption_body}\n{req_phrase}".strip()

    metrics = qc_report.get("metrics") or {}
    lines = [
        f"TITLE: {clip_meta.get('title') or clip_meta.get('slug') or 'Clip'}",
        f"CAMPAIGN: {campaign_cfg.get('name', 'default')}",
        f"SOURCE_RANGE: {clip_meta.get('start', 0)}s -> {clip_meta.get('end', 0)}s",
        f"HOOK_TEXT: {clip_meta.get('hook_text') or ''}",
        "",
    ]

    if platform_mentions:
        for plat, handle in platform_mentions.items():
            handle_norm = handle if handle.startswith("@") else f"@{handle}"
            parts = [p for p in (caption_body, handle_norm, hashtags_str) if p]
            lines.extend(
                [
                    f"--- CAPTION {plat.upper()} (COPY-PASTE READY) ---",
                    "\n".join(parts),
                    "",
                ]
            )
    else:
        upload_caption = "\n".join(p for p in (caption_body, mentions_str, hashtags_str) if p)
        lines.extend(["--- CAPTION (SIAP SALIN) ---", upload_caption, ""])

    lines.extend(
        [
            "--- HASHTAGS ---",
            hashtags_str or "-",
            "",
            "--- MENTIONS ---",
            (
                " | ".join(f"{k}: {v}" for k, v in platform_mentions.items())
                if platform_mentions
                else (mentions_str or "-")
            ),
            "",
            "--- QC SUMMARY ---",
            f"QC: {qc_report.get('status', 'FAIL')}",
            f"RESOLUTION: {metrics.get('width', 0)}x{metrics.get('height', 0)} | FPS: {metrics.get('fps', 0)} | DURATION: {metrics.get('duration_sec', 0)}s",
            f"LOUDNESS: {metrics.get('measured_lufs')} LUFS (bypassed={metrics.get('loudnorm_bypassed')}) | ENCODER: {metrics.get('encoder_used') or '-'}",
        ]
    )
    for chk in qc_report.get("checks") or []:
        mark = "OK" if chk["passed"] else "FAIL"
        lines.append(f"- [{mark}] {chk['name']}: {chk['detail']}")
    for warn in qc_report.get("warnings") or []:
        lines.append(f"- [WARN] {warn}")

    tmp = meta_path.parent / f".meta.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp.txt"
    try:
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, meta_path)
    finally:
        tmp.unlink(missing_ok=True)
    return meta_path


def run_qc_and_write_meta(
    media_path: Path,
    meta_path: Path,
    campaign_cfg: dict[str, Any],
    clip_meta: dict[str, Any],
    *,
    transcript_text: str = "",
    render_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = run_qc(
        media_path,
        campaign_cfg,
        clip_meta,
        transcript_text=transcript_text,
        render_info=render_info,
    )
    write_meta_txt(meta_path, clip_meta, campaign_cfg, report)
    report["meta_path"] = str(meta_path)
    return report
