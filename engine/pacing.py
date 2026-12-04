from __future__ import annotations

import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

logger = logging.getLogger("clip_engine")

FILLER_WORDS = frozenset(
    {
        "um",
        "umm",
        "ummm",
        "uh",
        "uhh",
        "uhhh",
        "er",
        "erm",
        "ah",
        "ahh",
        "eh",
        "ehh",
        "em",
        "emm",
        "hmm",
        "hmmm",
        "anu",
    }
)

DEFAULT_MIN_SILENCE_SEC = 0.45
DEFAULT_SILENCE_DB = -35.0
DEFAULT_PADDING_SEC = 0.08
MIN_KEEP_SLIVER_SEC = 0.10
MAX_KEEP_SEGMENTS = 40

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")
_ALPHA_ONLY_RE = re.compile(r"[^a-z]+")


def _merge_intervals(
    intervals: list[tuple[float, float]],
    *,
    merge_gap: float = 0.0,
) -> list[tuple[float, float]]:
    cleaned = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_gap:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_intervals(
    bases: list[tuple[float, float]],
    protects: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    if not bases or not protects:
        return list(bases)
    merged_protects = _merge_intervals(protects, merge_gap=0.0)
    result: list[tuple[float, float]] = []
    for bs, be in bases:
        cursor = bs
        for ps, pe in merged_protects:
            if pe <= cursor:
                continue
            if ps >= be:
                break
            if ps > cursor:
                result.append((cursor, min(ps, be)))
            cursor = max(cursor, pe)
            if cursor >= be:
                break
        if cursor < be:
            result.append((cursor, be))
    return result


def _invert_cuts_to_keeps(
    cuts: list[tuple[float, float]],
    clip_duration: float,
) -> list[tuple[float, float]]:
    keeps: list[tuple[float, float]] = []
    cursor = 0.0
    for cs, ce in _merge_intervals(cuts, merge_gap=0.0):
        cs_c = max(0.0, min(clip_duration, cs))
        ce_c = max(cs_c, min(clip_duration, ce))
        if cs_c - cursor >= MIN_KEEP_SLIVER_SEC:
            keeps.append((cursor, cs_c))
        cursor = max(cursor, ce_c)
    if clip_duration - cursor >= MIN_KEEP_SLIVER_SEC:
        keeps.append((cursor, clip_duration))
    return keeps


def detect_silence_intervals(
    section_path: Path,
    trim_offset: float,
    clip_duration: float,
    *,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    silence_db: float = DEFAULT_SILENCE_DB,
    ffmpeg_bin: str | None = None,
) -> list[tuple[float, float]]:
    """Detect silent intervals within [trim_offset, trim_offset + clip_duration] via FFmpeg silencedetect."""
    if clip_duration <= 0.2 or not section_path.is_file():
        return []
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path:
        logger.warning("FFmpeg tidak ditemukan untuk silencedetect.")
        return []

    af = (
        f"atrim=start={max(0.0, float(trim_offset)):.3f}:duration={float(clip_duration):.3f},"
        f"asetpts=PTS-STARTPTS,"
        f"silencedetect=noise={float(silence_db):.1f}dB:d={float(min_silence_sec):.2f}"
    )
    cmd = [
        bin_path,
        "-hide_banner",
        "-nostats",
        "-i",
        str(section_path),
        "-vn",
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("FFmpeg silencedetect gagal: %s", exc)
        return []

    if proc.returncode != 0:
        logger.warning("FFmpeg silencedetect exit %d; lewati potong diam.", proc.returncode)
        return []

    intervals: list[tuple[float, float]] = []
    open_start: float | None = None
    for line in (proc.stderr or "").splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            open_start = max(0.0, min(clip_duration, float(m_start.group(1))))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and open_start is not None:
            end_t = max(open_start, min(clip_duration, float(m_end.group(1))))
            if end_t > open_start:
                intervals.append((open_start, end_t))
            open_start = None
    if open_start is not None and clip_duration > open_start:
        intervals.append((open_start, float(clip_duration)))
    return intervals


def _word_text(w: dict[str, Any]) -> str:
    return str(w.get("word") if "word" in w else w.get("kata", "")).strip()


def _word_bounds(w: dict[str, Any], clip_duration: float) -> tuple[float, float]:
    s = float(w.get("start") if "start" in w else w.get("rel_mulai", 0.0))
    e = float(w.get("end") if "end" in w else w.get("rel_selesai", s + 0.16))
    s = max(0.0, min(clip_duration, s))
    e = max(s, min(clip_duration, e))
    return s, e


def _is_filler_word(text: str) -> bool:
    normalized = _ALPHA_ONLY_RE.sub("", text.lower())
    return bool(normalized and normalized in FILLER_WORDS)


def detect_filler_intervals(
    words: list[dict[str, Any]],
    clip_duration: float,
) -> list[tuple[float, float]]:
    """Detect filler-word intervals ('um', 'uh', 'eh', 'hmm', ...) from word tokens."""
    if not words or clip_duration <= 0.1:
        return []
    cuts: list[tuple[float, float]] = []
    for w in words:
        if not _is_filler_word(_word_text(w)):
            continue
        s, e = _word_bounds(w, clip_duration)
        if 0.06 <= (e - s) <= 1.50:
            cuts.append((s, e))
    return cuts


def _noop_plan(
    clip_duration: float,
    *,
    enabled: bool,
    remove_silence: bool,
    remove_fillers: bool,
    min_silence_sec: float,
    skipped_reason: str | None = None,
) -> dict[str, Any]:
    dur = round(max(0.0, float(clip_duration)), 3)
    return {
        "enabled": bool(enabled),
        "applied": False,
        "skipped_reason": skipped_reason,
        "remove_silence": bool(remove_silence),
        "remove_fillers": bool(remove_fillers),
        "min_silence_sec": round(float(min_silence_sec), 2),
        "original_duration": dur,
        "effective_duration": dur,
        "removed_sec": 0.0,
        "cut_count": 0,
        "keep_segments": [[0.0, dur]] if dur > 0 else [],
    }


def compute_jumpcut_plan(
    *,
    section_path: Path | None,
    trim_offset: float,
    clip_duration: float,
    words: list[dict[str, Any]] | None = None,
    remove_silence: bool = True,
    remove_fillers: bool = True,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    padding_sec: float = DEFAULT_PADDING_SEC,
    silence_db: float = DEFAULT_SILENCE_DB,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Compute compacted keep_segments plan by removing dead silences and filler words."""
    enabled = bool(remove_silence or remove_fillers)
    if not enabled or clip_duration <= 0.5:
        return _noop_plan(
            clip_duration,
            enabled=enabled,
            remove_silence=remove_silence,
            remove_fillers=remove_fillers,
            min_silence_sec=min_silence_sec,
            skipped_reason=None if not enabled else "duration_too_short",
        )

    word_list = list(words or [])
    cuts: list[tuple[float, float]] = []

    if remove_silence and section_path is not None and section_path.is_file():
        raw_silences = detect_silence_intervals(
            section_path,
            trim_offset,
            clip_duration,
            min_silence_sec=min_silence_sec,
            silence_db=silence_db,
            ffmpeg_bin=ffmpeg_bin,
        )
        pad = max(0.0, float(padding_sec))
        padded_silences = [
            (s + pad, e - pad)
            for s, e in raw_silences
            if (e - s) - 2.0 * pad >= 0.12
        ]
        if word_list and padded_silences:
            speech_protect = [
                (max(0.0, ws - 0.03), min(clip_duration, we + 0.03))
                for w in word_list
                if not _is_filler_word(_word_text(w))
                for ws, we in [_word_bounds(w, clip_duration)]
                if we > ws
            ]
            padded_silences = [
                (s, e)
                for s, e in _subtract_intervals(padded_silences, speech_protect)
                if (e - s) >= 0.12
            ]
        cuts.extend(padded_silences)

    if remove_fillers and word_list:
        cuts.extend(detect_filler_intervals(word_list, clip_duration))

    merged_cuts = _merge_intervals(cuts, merge_gap=0.12)
    if not merged_cuts:
        return _noop_plan(
            clip_duration,
            enabled=True,
            remove_silence=remove_silence,
            remove_fillers=remove_fillers,
            min_silence_sec=min_silence_sec,
            skipped_reason="nothing_to_cut",
        )

    keeps = _invert_cuts_to_keeps(merged_cuts, clip_duration)
    if len(keeps) > MAX_KEEP_SEGMENTS:
        top_cuts = sorted(merged_cuts, key=lambda iv: iv[1] - iv[0], reverse=True)[
            : MAX_KEEP_SEGMENTS - 1
        ]
        keeps = _invert_cuts_to_keeps(top_cuts, clip_duration)

    if not keeps:
        return _noop_plan(
            clip_duration,
            enabled=True,
            remove_silence=remove_silence,
            remove_fillers=remove_fillers,
            min_silence_sec=min_silence_sec,
            skipped_reason="too_aggressive",
        )

    effective_duration = sum(e - s for s, e in keeps)
    if effective_duration < max(2.0, clip_duration * 0.25):
        return _noop_plan(
            clip_duration,
            enabled=True,
            remove_silence=remove_silence,
            remove_fillers=remove_fillers,
            min_silence_sec=min_silence_sec,
            skipped_reason="too_aggressive",
        )

    removed_sec = clip_duration - effective_duration
    if removed_sec < 0.15:
        return _noop_plan(
            clip_duration,
            enabled=True,
            remove_silence=remove_silence,
            remove_fillers=remove_fillers,
            min_silence_sec=min_silence_sec,
            skipped_reason="nothing_to_cut",
        )

    cut_count = (
        max(0, len(keeps) - 1)
        + (1 if keeps[0][0] > 0.05 else 0)
        + (1 if clip_duration - keeps[-1][1] > 0.05 else 0)
    )
    return {
        "enabled": True,
        "applied": True,
        "skipped_reason": None,
        "remove_silence": bool(remove_silence),
        "remove_fillers": bool(remove_fillers),
        "min_silence_sec": round(float(min_silence_sec), 2),
        "original_duration": round(float(clip_duration), 3),
        "effective_duration": round(effective_duration, 3),
        "removed_sec": round(removed_sec, 3),
        "cut_count": int(cut_count),
        "keep_segments": [[round(s, 3), round(e, 3)] for s, e in keeps],
    }


def _segment_offsets(
    keep_segments: list[list[float]] | list[tuple[float, float]],
) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    acc = 0.0
    for seg in keep_segments:
        s, e = float(seg[0]), float(seg[1])
        if e > s:
            out.append((s, e, acc))
            acc += e - s
    return out


def remap_timeline_time(
    t: float,
    keep_segments: list[list[float]] | list[tuple[float, float]],
    *,
    tol: float = 0.02,
) -> float | None:
    """Map an original clip timestamp onto compacted jump-cut time, or None if cut."""
    val = float(t)
    for s, e, acc in _segment_offsets(keep_segments):
        if (s - tol) <= val <= (e + tol):
            clamped = max(s, min(e, val))
            return round(acc + (clamped - s), 3)
    return None


def remap_timeline_time_nearest(
    t: float,
    keep_segments: list[list[float]] | list[tuple[float, float]],
) -> float:
    """Map an original clip timestamp onto compacted time, snapping cut points to nearest boundary."""
    offsets = _segment_offsets(keep_segments)
    if not offsets:
        return max(0.0, float(t))
    val = float(t)
    best_dist = float("inf")
    best_out = 0.0
    for s, e, acc in offsets:
        if s <= val <= e:
            return round(acc + (val - s), 3)
        if val < s:
            dist = s - val
            cand = acc
        else:
            dist = val - e
            cand = acc + (e - s)
        if dist < best_dist:
            best_dist = dist
            best_out = cand
    return round(best_out, 3)


def remap_words_for_keep_segments(
    words: list[dict[str, Any]],
    keep_segments: list[list[float]] | list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Drop words inside removed intervals and shift kept words monotonically onto compacted timeline."""
    offsets = _segment_offsets(keep_segments)
    if not offsets:
        return list(words)
    total_dur = offsets[-1][2] + (offsets[-1][1] - offsets[-1][0])

    remapped: list[dict[str, Any]] = []
    for w in words:
        s = float(w.get("start") if "start" in w else w.get("rel_mulai", 0.0))
        e = float(w.get("end") if "end" in w else w.get("rel_selesai", s + 0.16))
        mid = 0.5 * (s + e)
        if remap_timeline_time(mid, keep_segments, tol=0.02) is None:
            continue
        new_s = remap_timeline_time_nearest(s, keep_segments)
        new_e = remap_timeline_time_nearest(e, keep_segments)
        if remapped:
            prev_s = float(remapped[-1].get("start", remapped[-1].get("rel_mulai", 0.0)))
            new_s = max(new_s, prev_s)
        new_s = max(0.0, min(total_dur, new_s))
        new_e = max(new_s + 0.04, min(total_dur, new_e))
        if new_s >= total_dur:
            continue
        entry = dict(w)
        entry["start"] = round(new_s, 3)
        entry["end"] = round(min(total_dur, new_e), 3)
        if "rel_mulai" in entry:
            entry["rel_mulai"] = entry["start"]
        if "rel_selesai" in entry:
            entry["rel_selesai"] = entry["end"]
        remapped.append(entry)
    return remapped


def remap_track_for_keep_segments(
    track: dict[str, Any],
    keep_segments: list[list[float]] | list[tuple[float, float]],
) -> dict[str, Any]:
    """Remap face-follow keyframes onto compacted jump-cut timeline with strictly increasing timestamps."""
    updated = dict(track)
    kfs = list(track.get("keyframes") or [])
    if not kfs or not keep_segments:
        return updated

    remapped_kfs: list[dict[str, float]] = []
    for kf in kfs:
        t_new = remap_timeline_time_nearest(float(kf.get("t", 0.0)), keep_segments)
        cx = round(float(kf.get("cx", 0.5)), 4)
        if remapped_kfs and t_new <= remapped_kfs[-1]["t"]:
            if abs(t_new - remapped_kfs[-1]["t"]) < 1e-3:
                remapped_kfs[-1] = {"t": round(t_new, 3), "cx": cx}
            continue
        remapped_kfs.append({"t": round(t_new, 3), "cx": cx})

    if not remapped_kfs:
        remapped_kfs = [{"t": 0.0, "cx": round(float(track.get("mean_cx", 0.5)), 4)}]
    elif remapped_kfs[0]["t"] > 0.0:
        remapped_kfs.insert(0, {"t": 0.0, "cx": remapped_kfs[0]["cx"]})

    updated["keyframes"] = remapped_kfs
    return updated


def build_video_keep_segments_filter(
    trim_offset: float,
    keep_segments: list[list[float]] | list[tuple[float, float]],
    out_label: str = "[v_trim]",
) -> list[str]:
    """Build FFmpeg video trim/concat filter parts for compacted keep_segments."""
    base = max(0.0, float(trim_offset))
    segs = [(float(s), float(e)) for s, e in keep_segments if float(e) > float(s)]
    if len(segs) <= 1:
        s, e = segs[0] if segs else (0.0, 0.2)
        return [
            f"[0:v]trim=start={base + s:.3f}:end={base + e:.3f},setpts=PTS-STARTPTS{out_label}"
        ]

    n = len(segs)
    split_labels = "".join(f"[v_js{i}]" for i in range(n))
    parts: list[str] = [f"[0:v]split={n}{split_labels}"]
    concat_inputs: list[str] = []
    for i, (s, e) in enumerate(segs):
        parts.append(
            f"[v_js{i}]trim=start={base + s:.3f}:end={base + e:.3f},setpts=PTS-STARTPTS[v_jk{i}]"
        )
        concat_inputs.append(f"[v_jk{i}]")
    parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0{out_label}")
    return parts


def build_audio_keep_segments_filter(
    audio_input_idx: int,
    trim_offset: float,
    keep_segments: list[list[float]] | list[tuple[float, float]],
    out_label: str = "[a_base]",
) -> list[str]:
    """Build FFmpeg audio atrim/concat filter parts for compacted keep_segments."""
    base = max(0.0, float(trim_offset))
    segs = [(float(s), float(e)) for s, e in keep_segments if float(e) > float(s)]
    if len(segs) <= 1:
        s, e = segs[0] if segs else (0.0, 0.2)
        return [
            f"[{audio_input_idx}:a]atrim=start={base + s:.3f}:end={base + e:.3f},"
            f"asetpts=PTS-STARTPTS,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo{out_label}"
        ]

    n = len(segs)
    split_labels = "".join(f"[a_js{i}]" for i in range(n))
    parts: list[str] = [f"[{audio_input_idx}:a]asplit={n}{split_labels}"]
    concat_inputs: list[str] = []
    for i, (s, e) in enumerate(segs):
        parts.append(
            f"[a_js{i}]atrim=start={base + s:.3f}:end={base + e:.3f},asetpts=PTS-STARTPTS[a_jk{i}]"
        )
        concat_inputs.append(f"[a_jk{i}]")
    parts.append(
        f"{''.join(concat_inputs)}concat=n={n}:v=0:a=1,"
        f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo{out_label}"
    )
    return parts
