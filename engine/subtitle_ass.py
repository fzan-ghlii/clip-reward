from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any
import uuid

from engine.config import ASSETS_DIR

FONTS_DIR = ASSETS_DIR / "fonts"
SINGLE_WEIGHT_DISPLAY_FONTS = ("anton", "bebas", "impact", "extrabold", "semibold", "black", "heavy")
PAUSE_SPLIT_THRESHOLD_SEC = 0.40
SENTENCE_END_PUNCT = (".", "?", "!")
HEX_COLOR_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_HOOK_EXPLICIT_SPAN_RE = re.compile(r"\*\*([^*]+)\*\*|\*([^*]+)\*")
_HOOK_AUTO_NUMBER_RE = re.compile(
    r"(?i)(?:rp\.?\s*|usd\s*|\$)?\d+(?:[.,]\d+)*(?:\s*(?:%|x|k|m|b|rb|jt))?"
)


class AssBuildError(RuntimeError):
    """Raised when building an ASS subtitle script fails."""


def hex_to_ass_color(raw_hex: str, alpha_hex: str = "00") -> str:
    match = HEX_COLOR_RE.match((raw_hex or "").strip())
    if not match:
        raise ValueError(f"Warna hex tidak valid: {raw_hex}")
    rgb = match.group(1).upper()
    rr, gg, bb = rgb[0:2], rgb[2:4], rgb[4:6]
    aa = (alpha_hex or "00").strip().upper()[:2].zfill(2)
    return f"&H{aa}{bb}{gg}{rr}"


def format_ass_timestamp(seconds: float) -> str:
    safe_cs = max(0, int(round(float(seconds) * 100)))
    total_sec, cs = divmod(safe_cs, 100)
    hrs, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def escape_ass_text(text: str) -> str:
    if not text:
        return ""
    cleaned = " ".join(str(text).splitlines()).strip()
    return cleaned.replace("{", "｛").replace("}", "｝").replace("\\", "＼")


def _bold_flag_for_font(font_name: str) -> int:
    # Single-weight display fonts (Anton, Bebas, Impact) must use Bold=0 so libass matches them cleanly.
    return 0 if any(k in font_name.lower() for k in SINGLE_WEIGHT_DISPLAY_FONTS) else -1


def _clean_font_name(raw: Any, default: str = "Anton") -> str:
    name = str(raw or default).strip().replace(".ttf", "").replace(".otf", "").strip()
    return name or default


def format_hook_ass_text(
    raw_text: str,
    *,
    primary_ass: str,
    highlight_ass: str,
    outline_ass: str,
    uppercase: bool,
    max_chars_per_line: int,
    max_lines: int = 3,
) -> tuple[str, int]:
    """Format top hook text with *keyword* / **keyword** or automatic number highlighting."""
    cleaned = " ".join(str(raw_text or "").splitlines()).strip()
    if not cleaned:
        return "", 0

    spans: list[tuple[str, bool]] = []
    if _HOOK_EXPLICIT_SPAN_RE.search(cleaned):
        cursor = 0
        for m in _HOOK_EXPLICIT_SPAN_RE.finditer(cleaned):
            if m.start() > cursor:
                spans.append((cleaned[cursor : m.start()], False))
            inner = m.group(1) if m.group(1) is not None else m.group(2)
            spans.append((inner or "", True))
            cursor = m.end()
        if cursor < len(cleaned):
            spans.append((cleaned[cursor:], False))
    else:
        cursor = 0
        for m in _HOOK_AUTO_NUMBER_RE.finditer(cleaned):
            if m.start() > cursor:
                spans.append((cleaned[cursor : m.start()], False))
            spans.append((m.group(0), True))
            cursor = m.end()
        if cursor < len(cleaned):
            spans.append((cleaned[cursor:], False))

    tokens: list[tuple[str, bool]] = []
    for seg_text, is_hl in spans:
        for word in seg_text.split():
            txt = word.upper() if uppercase else word
            esc = escape_ass_text(txt)
            if esc:
                tokens.append((esc, is_hl))

    if not tokens:
        return "", 0

    lines: list[list[tuple[str, bool]]] = []
    cur_line: list[tuple[str, bool]] = []
    cur_len = 0
    budget = max(8, int(max_chars_per_line))
    limit_lines = max(1, int(max_lines))

    for tok_text, is_hl in tokens:
        tok_len = len(tok_text)
        added = tok_len if not cur_line else tok_len + 1
        if cur_line and (cur_len + added) > budget and len(lines) + 1 < limit_lines:
            lines.append(cur_line)
            cur_line = [(tok_text, is_hl)]
            cur_len = tok_len
        else:
            cur_line.append((tok_text, is_hl))
            cur_len += added
    if cur_line:
        lines.append(cur_line)

    rendered_lines: list[str] = []
    for ln in lines:
        parts: list[str] = []
        for tok_text, is_hl in ln:
            if is_hl:
                parts.append(
                    f"{{\\1c{highlight_ass}\\3c{outline_ass}}}{tok_text}{{\\1c{primary_ass}\\3c{outline_ass}}}"
                )
            else:
                parts.append(tok_text)
        rendered_lines.append(" ".join(parts))

    return "\\N".join(rendered_lines), len(rendered_lines)


def _prepare_tokens(
    raw_words: list[dict[str, Any]],
    *,
    uppercase: bool,
    max_chars_per_line: int,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    hard_split_limit = max(max_chars_per_line + 4, int(round(max_chars_per_line * 1.32)))

    for w in raw_words:
        raw_text = str(w.get("word") if "word" in w else w.get("kata", "")).strip()
        if not raw_text:
            continue
        if uppercase:
            raw_text = raw_text.upper()
        escaped = escape_ass_text(raw_text)
        if not escaped:
            continue

        rel_s = max(0.0, float(w.get("start") if "start" in w else w.get("rel_mulai", 0.0)))
        rel_e = max(rel_s + 0.04, float(w.get("end") if "end" in w else w.get("rel_selesai", rel_s + 0.16)))

        if len(escaped) > hard_split_limit:
            piece_len = max(6, max_chars_per_line - 1)
            parts: list[str] = []
            cursor = 0
            while cursor < len(escaped):
                if len(escaped) - cursor <= max_chars_per_line:
                    parts.append(escaped[cursor:])
                    break
                parts.append(escaped[cursor : cursor + piece_len] + "-")
                cursor += piece_len
            step = (rel_e - rel_s) / len(parts)
            for idx, part in enumerate(parts):
                sx = max(75, int(round(100.0 * max_chars_per_line / len(part)))) if len(part) > max_chars_per_line else 100
                prepared.append(
                    {
                        "text": part,
                        "char_len": min(len(part), max_chars_per_line),
                        "scale_x": sx,
                        "start": round(rel_s + idx * step, 3),
                        "end": round(rel_s + (idx + 1) * step, 3),
                    }
                )
        else:
            sx = max(75, int(round(100.0 * max_chars_per_line / len(escaped)))) if len(escaped) > max_chars_per_line else 100
            prepared.append(
                {
                    "text": escaped,
                    "char_len": min(len(escaped), max_chars_per_line),
                    "scale_x": sx,
                    "start": round(rel_s, 3),
                    "end": round(rel_e, 3),
                }
            )

    prepared.sort(key=lambda item: (item["start"], item["end"]))
    return prepared


def wrap_chunk_lines(
    chunk: list[dict[str, Any]],
    max_chars_per_line: int,
    max_lines: int = 2,
) -> list[list[dict[str, Any]]] | None:
    if not chunk:
        return []
    total_chars = sum(item["char_len"] for item in chunk) + max(0, len(chunk) - 1)
    if total_chars <= max_chars_per_line:
        return [chunk]
    if max_lines <= 1 or len(chunk) < 2:
        return None

    best_split: int | None = None
    best_diff = 999999
    for split_idx in range(1, len(chunk)):
        line1, line2 = chunk[:split_idx], chunk[split_idx:]
        len1 = sum(x["char_len"] for x in line1) + max(0, len(line1) - 1)
        len2 = sum(x["char_len"] for x in line2) + max(0, len(line2) - 1)
        if len1 <= max_chars_per_line and len2 <= max_chars_per_line:
            diff = abs(len1 - len2)
            if diff < best_diff:
                best_diff = diff
                best_split = split_idx
    if best_split is None:
        return None
    return [chunk[:best_split], chunk[best_split:]]


def pack_words_into_chunks(
    tokens: list[dict[str, Any]],
    *,
    max_chars_per_line: int,
    max_lines: int = 2,
) -> list[list[list[dict[str, Any]]]]:
    max_words_per_chunk = 3 if max_lines == 1 else 6
    chunks_wrapped: list[list[list[dict[str, Any]]]] = []
    current: list[dict[str, Any]] = []

    for tok in tokens:
        if not current:
            current = [tok]
            continue
        prev = current[-1]
        has_pause = (tok["start"] - prev["end"]) >= PAUSE_SPLIT_THRESHOLD_SEC
        ends_sentence = any(prev["text"].endswith(p) for p in SENTENCE_END_PUNCT)
        candidate = current + [tok]
        wrapped_candidate = (
            None
            if (len(candidate) > max_words_per_chunk or has_pause or ends_sentence)
            else wrap_chunk_lines(candidate, max_chars_per_line, max_lines=max_lines)
        )
        if wrapped_candidate is not None:
            current = candidate
        else:
            prev_wrapped = wrap_chunk_lines(current, max_chars_per_line, max_lines=max_lines)
            chunks_wrapped.append(prev_wrapped if prev_wrapped is not None else [current])
            current = [tok]

    if current:
        last_wrapped = wrap_chunk_lines(current, max_chars_per_line, max_lines=max_lines)
        chunks_wrapped.append(last_wrapped if last_wrapped is not None else [current])
    return chunks_wrapped


def _resolve_chunk_word_slices(
    flat_words: list[dict[str, Any]],
    next_chunk_start: float | None,
    clip_duration: float,
) -> list[tuple[float, float]]:
    n = len(flat_words)
    c_start = max(0.0, flat_words[0]["start"])
    raw_last_end = max(c_start + 0.18, flat_words[-1]["end"] + 0.14)
    ceiling = clip_duration if clip_duration > 0 else raw_last_end + 1.0
    if next_chunk_start is not None:
        ceiling = min(ceiling, max(c_start + 0.12 * n, next_chunk_start))
    c_end = min(ceiling, max(c_start + 0.12 * n, raw_last_end))

    if n == 1:
        return [(round(c_start, 3), round(max(c_start + 0.12, c_end), 3))]

    points = [c_start]
    min_step = min(0.12, max(0.04, (c_end - c_start) / (n + 1)))
    for idx in range(1, n):
        raw_st = flat_words[idx]["start"]
        lo = points[-1] + min_step
        hi = c_end - min_step * (n - idx)
        pt = points[-1] + (c_end - points[-1]) / (n - idx + 1) if lo >= hi else max(lo, min(hi, raw_st))
        points.append(pt)
    points.append(max(points[-1] + min_step, c_end))
    return [(round(points[k], 3), round(max(points[k] + 0.04, points[k + 1]), 3)) for k in range(n)]


def build_ass_karaoke(
    words: list[dict[str, Any]],
    *,
    clip_duration: float,
    caption_cfg: dict[str, Any] | None = None,
    hook_cfg: dict[str, Any] | None = None,
    hook_text_value: str = "",
    play_res_x: int = 1080,
    play_res_y: int = 1920,
) -> dict[str, Any]:
    """Build complete ASS v4+ script with independent HookText and Karaoke caption fonts."""
    cap = caption_cfg or {}
    hk = hook_cfg or {}
    cap_enabled = bool(cap.get("enabled", True)) and bool(words)
    hk_enabled = bool(hk.get("enabled", True)) and bool((hook_text_value or "").strip())
    if not cap_enabled and not hk_enabled:
        raise AssBuildError("Tidak ada caption maupun hook_text aktif untuk dibuat file ASS.")

    scale_ratio = play_res_y / 1920.0
    margin_h = max(48, int(round(play_res_x * 0.075)))
    usable_w = max(240, play_res_x - 2 * margin_h)
    center_x = play_res_x // 2
    back_ass = "&H80000000"

    cap_font = _clean_font_name(cap.get("font"), "Anton")
    cap_bold = _bold_flag_for_font(cap_font)
    cap_size = max(24, int(round(max(32, min(140, int(cap.get("size", 72)))) * scale_ratio)))
    cap_outline_w = round(max(1.5, float(cap.get("outline", 5.0)) * scale_ratio), 1)
    cap_shadow_w = round(max(1.0, cap_outline_w * 0.38), 1)
    cap_uppercase = bool(cap.get("uppercase", True))
    cap_max_lines = 1 if int(cap.get("max_lines", 2)) <= 1 else 2
    safe_bottom_pct = max(0.10, min(0.70, float(cap.get("safe_bottom_pct", 0.18))))
    safe_bottom_px = int(round(play_res_y * safe_bottom_pct))
    sub_y = play_res_y - safe_bottom_px

    primary_ass = hex_to_ass_color(str(cap.get("primary_color", "#FFFFFF")))
    highlight_ass = hex_to_ass_color(str(cap.get("highlight_color", "#FFE600")))
    outline_ass = hex_to_ass_color(str(cap.get("outline_color", "#000000")))

    styles_lines: list[str] = []
    if cap_enabled:
        styles_lines.append(
            f"Style: Karaoke,{cap_font},{cap_size},{primary_ass},{primary_ass},{outline_ass},{back_ass},"
            f"{cap_bold},0,0,0,100,100,0,0,1,{cap_outline_w},{cap_shadow_w},2,{margin_h},{margin_h},{safe_bottom_px},1"
        )

    events: list[str] = []
    hook_applied = False
    hook_lines_count = 0
    if hk_enabled:
        hk_font = _clean_font_name(hk.get("font"), cap_font)
        hk_bold = _bold_flag_for_font(hk_font)
        hk_size = max(22, int(round(max(28, min(120, int(hk.get("size", 64)))) * scale_ratio)))
        hk_outline_w = round(max(1.5, cap_outline_w * 0.9), 1)
        hk_shadow_w = round(max(1.0, hk_outline_w * 0.38), 1)
        hk_primary = hex_to_ass_color(str(hk.get("primary_color", "#FFFFFF")))
        hk_highlight = hex_to_ass_color(str(hk.get("highlight_color", "#FF2D2D")))
        safe_top_pct = max(0.05, min(0.35, float(hk.get("safe_top_pct", 0.11))))
        top_y = int(round(play_res_y * safe_top_pct))
        dur_sec = float(hk.get("duration_sec", 0.0))
        hook_end = clip_duration if dur_sec <= 0 else min(clip_duration, dur_sec)
        hook_max_chars = max(10, int(usable_w / max(12.0, hk_size * 0.53)))
        hook_ass_text, hook_lines_count = format_hook_ass_text(
            hook_text_value,
            primary_ass=hk_primary,
            highlight_ass=hk_highlight,
            outline_ass=outline_ass,
            uppercase=cap_uppercase,
            max_chars_per_line=hook_max_chars,
            max_lines=3,
        )
        if hook_ass_text:
            hook_applied = True
            styles_lines.append(
                f"Style: HookText,{hk_font},{hk_size},{hk_primary},{hk_primary},{outline_ass},{back_ass},"
                f"{hk_bold},0,0,0,100,100,0,0,1,{hk_outline_w},{hk_shadow_w},8,{margin_h},{margin_h},{top_y},1"
            )
            events.append(
                f"Dialogue: 1,0:00:00.00,{format_ass_timestamp(hook_end)},HookText,,0,0,0,,"
                f"{{\\q2\\an8\\pos({center_x},{top_y})}}{hook_ass_text}"
            )

    max_chars_per_line = max(10, int(usable_w / max(12.0, cap_size * 0.53)))
    chunk_count = 0
    max_lines_observed = 0

    if cap_enabled:
        tokens = _prepare_tokens(words, uppercase=cap_uppercase, max_chars_per_line=max_chars_per_line)
        chunks = pack_words_into_chunks(tokens, max_chars_per_line=max_chars_per_line, max_lines=cap_max_lines)
        chunk_count = len(chunks)
        for c_idx, wrapped_lines in enumerate(chunks):
            max_lines_observed = max(max_lines_observed, len(wrapped_lines))
            flat_words = [w for ln in wrapped_lines for w in ln]
            next_start = chunks[c_idx + 1][0][0]["start"] if c_idx + 1 < len(chunks) else None
            slices = _resolve_chunk_word_slices(flat_words, next_start, clip_duration)
            for active_idx, (w_start, w_end) in enumerate(slices):
                if w_end <= w_start:
                    continue
                dur_ms = max(60, int(round((w_end - w_start) * 1000)))
                pop_ms = min(70, max(25, int(dur_ms * 0.35)))
                settle_ms = min(160, max(pop_ms + 25, int(dur_ms * 0.70)))
                rendered_lines: list[str] = []
                flat_cursor = 0
                for ln in wrapped_lines:
                    line_tokens: list[str] = []
                    for item in ln:
                        base_sx = int(item["scale_x"])
                        txt = item["text"]
                        if flat_cursor == active_idx:
                            pop_sx = min(118, int(round(base_sx * 1.14)))
                            settle_sx = min(110, int(round(base_sx * 1.06)))
                            tag = (
                                f"{{\\1c{highlight_ass}\\3c{outline_ass}"
                                f"\\fscx{base_sx}\\fscy100"
                                f"\\t(0,{pop_ms},\\fscx{pop_sx}\\fscy114)"
                                f"\\t({pop_ms},{settle_ms},\\fscx{settle_sx}\\fscy106)}}"
                                f"{txt}"
                                f"{{\\fscx100\\fscy100\\1c{primary_ass}\\3c{outline_ass}}}"
                            )
                            line_tokens.append(tag)
                        elif base_sx < 100:
                            line_tokens.append(f"{{\\fscx{base_sx}}}{txt}{{\\fscx100}}")
                        else:
                            line_tokens.append(txt)
                        flat_cursor += 1
                    rendered_lines.append(" ".join(line_tokens))
                joined_text = "\\N".join(rendered_lines)
                events.append(
                    f"Dialogue: 0,{format_ass_timestamp(w_start)},{format_ass_timestamp(w_end)},"
                    f"Karaoke,,0,0,0,,{{\\q2\\an2\\pos({center_x},{sub_y})}}{joined_text}"
                )

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "ScaledBorderAndShadow: yes\n"
        "WrapStyle: 2\n"
        "Collisions: Normal\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        + "\n".join(styles_lines)
        + "\n\n[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ass_text = header + "\n".join(events) + "\n"
    return {
        "ass_content": ass_text,
        "caption_applied": cap_enabled,
        "hook_applied": hook_applied,
        "hook_lines": hook_lines_count,
        "chunk_count": chunk_count,
        "event_count": len(events),
        "max_lines_observed": max_lines_observed,
        "fonts_dir": str(FONTS_DIR),
    }


def write_ass_file(ass_path: Path, ass_content: str) -> Path:
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ass_path.parent / f".{ass_path.stem}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp.ass"
    try:
        tmp.write_text(ass_content, encoding="utf-8")
        os.replace(tmp, ass_path)
    finally:
        tmp.unlink(missing_ok=True)
    return ass_path
