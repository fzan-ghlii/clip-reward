from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from dotenv import load_dotenv
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "work"
OUTPUT_DIR = ROOT_DIR / "output"
ASSETS_DIR = ROOT_DIR / "assets"
CAMPAIGNS_DIR = ROOT_DIR / "campaigns"
INBOX_DIR = ROOT_DIR / "inbox"

load_dotenv(ROOT_DIR / ".env")

ALLOWED_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1080x1920": (1080, 1920),
    "720x1280": (720, 1280),
}
ALLOWED_FPS = (30, 60)
ALLOWED_LAYOUTS = ("crop916", "fitblur", "split", "split_cam_top", "letterbox_portrait")
ALLOWED_ENCODERS = ("libx264", "h264_amf")
ALLOWED_WATERMARK_POSITIONS = ("top_left", "top_right", "bottom_left", "bottom_right", "bottom_center", "center", "full_canvas")
ALLOWED_AUDIO_MODES = ("normal", "music_1pct")


class ConfigError(ValueError):
    """Raised when campaign YAML or override validation fails."""


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overlay onto a copy of base."""
    out = copy.deepcopy(base)
    for key, val in (overlay or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def parse_override_value(raw: Any) -> Any:
    """Parse CLI override string into bool, int, float, JSON container, or string."""
    if not isinstance(raw, str):
        return raw
    trimmed = raw.strip()
    if not trimmed:
        return ""
    low = trimmed.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    if trimmed[0] in ("[", "{") or (trimmed[0] == '"' and trimmed[-1] == '"'):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            pass
    if re.fullmatch(r"-?\d+", trimmed):
        try:
            return int(trimmed)
        except ValueError:
            pass
    if re.fullmatch(r"-?\d+\.\d+", trimmed):
        try:
            return float(trimmed)
        except ValueError:
            pass
    return trimmed


def _set_dot_path(target: dict[str, Any], dot_key: str, value: Any) -> None:
    parts = [p.strip() for p in dot_key.split(".") if p.strip()]
    if not parts:
        raise ConfigError(f"Key override tidak valid: {dot_key!r}")
    cur = target
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _flat_override_items(overrides: list[str] | dict[str, Any] | None) -> list[tuple[str, Any]]:
    if not overrides:
        return []
    if isinstance(overrides, dict):
        items: list[tuple[str, Any]] = []
        for k, v in overrides.items():
            if isinstance(v, dict):
                for sub_k, sub_v in _flat_override_items(v):
                    items.append((f"{k}.{sub_k}", sub_v))
            else:
                items.append((str(k), v))
        return items
    parsed_items: list[tuple[str, Any]] = []
    for entry in overrides:
        if "=" not in entry:
            raise ConfigError(f"Format override harus key=val, diterima: {entry!r}")
        k, raw_v = entry.split("=", 1)
        parsed_items.append((k.strip(), parse_override_value(raw_v)))
    return parsed_items


def apply_overrides(
    cfg: dict[str, Any],
    overrides: list[str] | dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply dot-path overrides and enforce fast_gpu / music_1pct derived settings."""
    out = copy.deepcopy(cfg)
    explicit_keys: set[str] = set()
    for dot_key, val in _flat_override_items(overrides):
        _set_dot_path(out, dot_key, val)
        explicit_keys.add(dot_key)

    video = out.setdefault("video", {})
    if "video.fast_gpu" in explicit_keys:
        video["encoder"] = "h264_amf" if bool(video.get("fast_gpu")) else video.get("encoder", "libx264")
    elif bool(video.get("fast_gpu")):
        video["encoder"] = "h264_amf"

    audio = out.setdefault("audio", {})
    if str(audio.get("mode", "normal")).strip().lower() == "music_1pct":
        orig_vol = float(audio.get("original_volume", 1.0))
        if "audio.original_volume" not in explicit_keys or orig_vol > 0.10:
            audio["original_volume"] = 0.01 if orig_vol > 0.10 else orig_vol
    return out


def resolve_path(raw: str | Path | None, *, base_dir: Path | None = None) -> Path | None:
    """Resolve an absolute or workspace-relative path."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return None
    cand = Path(cleaned)
    if cand.is_absolute():
        return cand
    root = base_dir or ROOT_DIR
    return (root / cand).resolve()


def _validate_campaign(cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(cfg)

    dur = out.setdefault("duration", {})
    min_sec = float(dur.get("min_sec", 25))
    max_sec = float(dur.get("max_sec", 75))
    if min_sec <= 0 or max_sec < min_sec:
        raise ConfigError(f"Rentang durasi tidak valid: min={min_sec}, max={max_sec}")
    dur["min_sec"] = min_sec
    dur["max_sec"] = max_sec

    video = out.setdefault("video", {})
    res = str(video.get("resolution", "1080x1920")).strip().lower()
    if res not in ALLOWED_RESOLUTIONS:
        raise ConfigError(f"Resolusi tidak didukung: {res} (pilih 1080x1920 atau 720x1280)")
    w, h = ALLOWED_RESOLUTIONS[res]
    video["resolution"] = res
    video["width"] = w
    video["height"] = h

    fps = int(video.get("fps", 30))
    if fps not in ALLOWED_FPS:
        raise ConfigError(f"FPS tidak didukung: {fps} (pilih 30 atau 60)")
    video["fps"] = fps

    layout = str(video.get("layout", "crop916")).strip().lower()
    if layout not in ALLOWED_LAYOUTS:
        raise ConfigError(f"Layout tidak didukung: {layout}")
    video["layout"] = layout
    video["face_follow"] = bool(video.get("face_follow", True))

    encoder = str(video.get("encoder", "libx264")).strip().lower()
    if bool(video.get("fast_gpu", False)):
        encoder = "h264_amf"
    if encoder not in ALLOWED_ENCODERS:
        raise ConfigError(f"Encoder tidak didukung: {encoder}")
    video["encoder"] = encoder
    video["crf"] = int(video.get("crf", 20))
    video["preset"] = str(video.get("preset", "veryfast")).strip().lower()

    audio = out.setdefault("audio", {})
    mode = str(audio.get("mode", "normal")).strip().lower()
    if mode not in ALLOWED_AUDIO_MODES:
        raise ConfigError(f"Audio mode tidak didukung: {mode}")
    audio["mode"] = mode
    orig_vol = float(audio.get("original_volume", 0.01 if mode == "music_1pct" else 1.0))
    if mode == "music_1pct" and orig_vol > 0.10:
        orig_vol = 0.01
    if not (0.0 <= orig_vol <= 1.0):
        raise ConfigError("audio.original_volume harus antara 0.0 dan 1.0")
    audio["original_volume"] = round(orig_vol, 3)
    audio["loudness_target"] = float(audio.get("loudness_target", -14.0))
    audio["bgm_volume"] = float(audio.get("bgm_volume", 0.06))
    audio["campaign_track_volume"] = float(audio.get("campaign_track_volume", 1.0))
    audio["ducking"] = bool(audio.get("ducking", True))
    for k in ("bgm_path", "campaign_track_path"):
        raw_p = str(audio.get(k) or "").strip()
        audio[k] = str(resolve_path(raw_p)) if raw_p else ""

    wm = out.setdefault("watermark", {})
    wm["enabled"] = bool(wm.get("enabled", False))
    pos = str(wm.get("position", "top_right")).strip().lower()
    if pos not in ALLOWED_WATERMARK_POSITIONS:
        raise ConfigError(f"Posisi watermark tidak valid: {pos}")
    wm["position"] = pos
    wm["scale"] = float(wm.get("scale", 0.16))
    wm["opacity"] = float(wm.get("opacity", 0.85))
    raw_wm = str(wm.get("path") or "").strip()
    wm["path"] = str(resolve_path(raw_wm)) if raw_wm else ""

    comp = out.setdefault("compliance", {})
    comp["required_hashtags"] = [str(t).strip() for t in (comp.get("required_hashtags") or []) if str(t).strip()]
    comp["required_mentions"] = [str(m).strip() for m in (comp.get("required_mentions") or []) if str(m).strip()]
    comp["banned_words"] = [str(w).strip() for w in (comp.get("banned_words") or []) if str(w).strip()]
    comp["required_caption_phrase"] = str(comp.get("required_caption_phrase") or "").strip()
    raw_pm = comp.get("platform_mentions")
    if isinstance(raw_pm, dict):
        comp["platform_mentions"] = {
            str(k).strip().lower(): str(v).strip()
            for k, v in raw_pm.items()
            if str(k).strip() and str(v).strip()
        }
    else:
        comp["platform_mentions"] = {}

    out["name"] = str(out.get("name") or "default").strip()
    out["language"] = str(out.get("language") or "en").strip().lower()
    return out


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"File campaign YAML tidak ditemukan: {path}")
    parsed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(parsed, dict):
        raise ConfigError(f"Isi YAML harus berupa mapping object: {path}")
    return parsed


def load_campaign(
    campaign_path: str | Path | None = None,
    overrides: list[str] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load campaigns/_default.yaml merged with optional campaign YAML and CLI overrides."""
    default_path = CAMPAIGNS_DIR / "_default.yaml"
    cfg = _read_yaml_dict(default_path) if default_path.is_file() else {}

    if campaign_path:
        cand = Path(campaign_path)
        if not cand.is_file() and not cand.is_absolute():
            in_campaigns = CAMPAIGNS_DIR / cand
            with_yaml = CAMPAIGNS_DIR / f"{cand}.yaml"
            if in_campaigns.is_file():
                cand = in_campaigns
            elif with_yaml.is_file():
                cand = with_yaml
            else:
                cand = (ROOT_DIR / cand).resolve()
        if cand.resolve() != default_path.resolve():
            cfg = deep_merge(cfg, _read_yaml_dict(cand))

    cfg = apply_overrides(cfg, overrides)
    return _validate_campaign(cfg)


def _parse_fps_fraction(raw: str | None) -> float:
    if not raw or raw in ("0/0", "N/A"):
        return 0.0
    if "/" in raw:
        num_s, den_s = raw.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 2) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(raw), 2)
    except ValueError:
        return 0.0


def probe_media(target: str | Path, timeout: int = 25) -> dict[str, Any]:
    """Run ffprobe on a local path or HTTP URL and return normalized stream metadata."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe tidak ditemukan di PATH.")

    target_str = str(target)
    is_url = target_str.startswith(("http://", "https://"))
    if not is_url and not Path(target_str).is_file():
        raise FileNotFoundError(f"File media tidak ditemukan: {target_str}")

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            target_str,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe gagal membaca media: {(proc.stderr or '').strip()}")

    parsed = json.loads(proc.stdout or "{}")
    streams = parsed.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = parsed.get("format") or {}

    try:
        duration_sec = round(float(fmt.get("duration") or 0.0), 3)
    except (TypeError, ValueError):
        duration_sec = 0.0

    size_bytes = 0
    if not is_url:
        size_bytes = Path(target_str).stat().st_size
    elif fmt.get("size"):
        try:
            size_bytes = int(fmt["size"])
        except (TypeError, ValueError):
            size_bytes = 0

    width = int(v_stream.get("width") or 0) if v_stream else 0
    height = int(v_stream.get("height") or 0) if v_stream else 0
    fps = 0.0
    if v_stream:
        fps = _parse_fps_fraction(v_stream.get("avg_frame_rate")) or _parse_fps_fraction(
            v_stream.get("r_frame_rate")
        )

    return {
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}" if (width > 0 and height > 0) else "",
        "fps": fps,
        "video_codec": str(v_stream.get("codec_name") or "") if v_stream else "",
        "audio_codec": str(a_stream.get("codec_name") or "") if a_stream else "",
        "duration_sec": duration_sec,
        "size_bytes": size_bytes,
    }


def slugify(text: str, max_len: int = 48) -> str:
    """Create a Windows-safe alphanumeric/underscore slug."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned[:max_len].strip("_") or "clip")


def get_secret_env(key: str) -> str:
    return (os.environ.get(key) or "").strip()
