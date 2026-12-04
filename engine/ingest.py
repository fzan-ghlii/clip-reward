from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import uuid

import httpx
import yt_dlp

from engine.config import WORK_DIR, probe_media, slugify
from engine.transcribe import import_transcript_file

YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
TRANSCRIPT_EXTENSIONS = {".srt", ".vtt", ".txt", ".json"}


class IngestError(RuntimeError):
    """Raised when source validation, Dropbox checks, or metadata retrieval fails."""

    def __init__(self, message: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = payload or {}


def extract_youtube_video_id(raw_url: str) -> str | None:
    parsed = urlsplit((raw_url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = parsed.hostname.lower()
    cand: str | None = None
    if host == "youtu.be":
        cand = parsed.path.lstrip("/").split("/")[0]
    elif host in YOUTUBE_HOSTS:
        path = parsed.path.rstrip("/")
        if path in ("/watch", ""):
            cand = dict(parse_qsl(parsed.query)).get("v")
        else:
            m = re.match(r"^/(?:shorts|live|embed|v)/([A-Za-z0-9_-]{11})(?:/|$)", path)
            if m:
                cand = m.group(1)
    return cand if (cand and YOUTUBE_ID_RE.match(cand)) else None


def canonical_youtube_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def is_dropbox_url(raw_url: str) -> bool:
    host = (urlsplit((raw_url or "").strip()).hostname or "").lower()
    return host.endswith("dropbox.com") or host.endswith("dropboxusercontent.com")


def is_dropbox_folder_url(raw_url: str) -> bool:
    parsed = urlsplit((raw_url or "").strip())
    path = parsed.path.lower()
    return is_dropbox_url(raw_url) and (path.startswith("/scl/fo/") or path.startswith("/sh/"))


def normalize_dropbox_file_url(raw_url: str) -> str:
    """Convert Dropbox file share URL (/scl/fi/...) to direct download (?dl=1) preserving rlkey/st."""
    parsed = urlsplit(raw_url.strip())
    query_pairs = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "dl"]
    query_pairs.append(("dl", "1"))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query_pairs), ""))


def _source_json_path(source_id: str) -> Path:
    return WORK_DIR / source_id / "source.json"


def load_source(source_id: str) -> dict[str, Any]:
    path = _source_json_path(source_id)
    if not path.is_file():
        raise IngestError(f"Source '{source_id}' tidak ditemukan ({path}).")
    return json.loads(path.read_text(encoding="utf-8"))


def save_source(source_id: str, data: dict[str, Any]) -> Path:
    path = _source_json_path(source_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".source.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp.json"
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _make_source_id(prefix: str, seed: str, custom_id: str | None) -> str:
    if custom_id:
        return slugify(custom_id, max_len=48)
    short_hash = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{short_hash}"


def _extract_audio_ffmpeg(src_input: str, out_audio: Path) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise IngestError("FFmpeg tidak ditemukan di PATH.")
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_audio.parent / f".audio_{os.getpid()}_{uuid.uuid4().hex[:6]}{out_audio.suffix}"
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                src_input,
                "-vn",
                "-c:a",
                "aac",
                "-b:a",
                "96k",
                "-ac",
                "1",
                str(tmp),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 1024:
            raise IngestError(f"Gagal mengekstrak audio: {(proc.stderr or '').strip()}")
        os.replace(tmp, out_audio)
    finally:
        tmp.unlink(missing_ok=True)
    return out_audio


def _download_youtube_audio(video_id: str, work_dir: Path, cookies_path: Path | None) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    for cand in sorted(work_dir.glob("audio.*")):
        if cand.suffix.lower() not in (".part", ".ytdl", ".temp") and cand.stat().st_size > 5000:
            return cand
    url = canonical_youtube_url(video_id)
    last_exc: Exception | None = None
    for clients in (None, ["android", "ios", "web_embedded", "mweb", "web"]):
        opts: dict[str, Any] = {
            "format": "bestaudio[ext=m4a]/bestaudio/best[height<=360]/best",
            "outtmpl": str(work_dir / "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "nocheckcertificate": True,
            "socket_timeout": 15,
            "retries": 3,
        }
        if clients is not None:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        if cookies_path and cookies_path.is_file():
            opts["cookiefile"] = str(cookies_path)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            for cand in sorted(work_dir.glob("audio.*")):
                if cand.suffix.lower() not in (".part", ".ytdl", ".temp") and cand.stat().st_size > 5000:
                    return cand
        except Exception as exc:
            last_exc = exc
    raise IngestError(f"Gagal mengunduh audio YouTube: {last_exc}")


def ensure_source_audio(source_id: str) -> Path:
    """Return cached local audio path for Whisper Pass 1, extracting/downloading only if needed."""
    src = load_source(source_id)
    work_dir = WORK_DIR / source_id
    for cand in sorted(work_dir.glob("audio.*")):
        if cand.suffix.lower() not in (".part", ".ytdl", ".temp") and cand.stat().st_size > 1024:
            return cand

    mode = src.get("mode")
    if mode == "local":
        local_p = Path(src["local_path"])
        if not local_p.is_file():
            raise IngestError(f"File lokal sumber tidak ditemukan: {local_p}")
        return _extract_audio_ffmpeg(str(local_p), work_dir / "audio.m4a")
    if mode == "dropbox_downloaded":
        local_p = Path(src["local_path"])
        return _extract_audio_ffmpeg(str(local_p), work_dir / "audio.m4a")
    if mode == "dropbox_range":
        return _extract_audio_ffmpeg(str(src["direct_url"]), work_dir / "audio.m4a")
    if mode == "youtube":
        cookies = Path(src["cookies_path"]) if src.get("cookies_path") else None
        return _download_youtube_audio(str(src["video_id"]), work_dir, cookies)
    raise IngestError(f"Source mode '{mode}' belum memiliki video/audio untuk ditranskrip.")


def _check_dropbox_url(
    direct_url: str,
    http_client_factory: Callable[..., httpx.Client] = httpx.Client,
) -> tuple[bool, str]:
    """Validate Dropbox response is media (not HTML) and check HTTP Range support."""
    with http_client_factory(follow_redirects=True, timeout=25.0) as client:
        resp = client.get(direct_url, headers={"Range": "bytes=0-65535"})
        ctype = (resp.headers.get("content-type") or "").lower()
        if resp.status_code >= 400:
            raise IngestError(f"Dropbox mengembalikan HTTP {resp.status_code} untuk URL file.")
        if "text/html" in ctype or "application/xhtml" in ctype:
            raise IngestError(
                "Dropbox mengembalikan halaman HTML (kemungkinan link tidak valid, butuh login, atau limit bandwidth)."
            )
        accept_ranges = (resp.headers.get("accept-ranges") or "").lower()
        range_ok = resp.status_code == 206 or "bytes" in accept_ranges
        return range_ok, ctype


def _stream_download_dropbox(
    direct_url: str,
    dest_path: Path,
    http_client_factory: Callable[..., httpx.Client] = httpx.Client,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_path.parent / f".dl_{os.getpid()}_{uuid.uuid4().hex[:6]}.mp4"
    try:
        with http_client_factory(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", direct_url) as resp:
                resp.raise_for_status()
                ctype = (resp.headers.get("content-type") or "").lower()
                if "text/html" in ctype or "application/xhtml" in ctype:
                    raise IngestError("Dropbox mengembalikan HTML saat download streaming.")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
        os.replace(tmp, dest_path)
    finally:
        tmp.unlink(missing_ok=True)
    return dest_path


def _build_media_source_record(
    target: str,
    *,
    source_id: str,
    audio_only: bool,
    cookies_path: Path | None,
    http_client_factory: Callable[..., httpx.Client] = httpx.Client,
) -> dict[str, Any]:
    work_dir = WORK_DIR / source_id

    # 1. Dropbox
    if is_dropbox_url(target):
        if is_dropbox_folder_url(target):
            payload = {
                "mode": "dropbox_folder_unsupported",
                "url": target,
                "message": (
                    "Link folder Dropbox (/scl/fo/) tidak didukung untuk auto-download ZIP karena rawan gagal "
                    "untuk podcast multi-GB dan tidak bisa di-seek per timestamp."
                ),
                "recommended_actions": [
                    "Buka folder Dropbox di browser, pilih 1 episode lalu copy link file spesifik (/scl/fi/...).",
                    "Atau unduh 1 episode ke folder inbox/ lalu jalankan ingest file lokal.",
                    "Atau berikan file transkrip (.srt/.vtt/.txt) terlebih dahulu untuk workflow transcript-first.",
                ],
            }
            raise IngestError(payload["message"], payload=payload)

        direct_url = normalize_dropbox_file_url(target)
        range_ok, ctype = _check_dropbox_url(direct_url, http_client_factory=http_client_factory)
        if range_ok:
            meta = probe_media(direct_url)
            if not meta["has_video"] and not meta["has_audio"]:
                raise IngestError("File Dropbox tidak memiliki stream video maupun audio yang valid.")
            record: dict[str, Any] = {
                "source_id": source_id,
                "mode": "dropbox_range",
                "url": target,
                "direct_url": direct_url,
                "content_type": ctype,
                "range_supported": True,
                "duration": meta["duration_sec"],
                "fps": meta["fps"],
                "resolution": meta["resolution"],
                "width": meta["width"],
                "height": meta["height"],
                "has_video": meta["has_video"],
                "has_audio": meta["has_audio"],
            }
            if audio_only:
                audio_p = _extract_audio_ffmpeg(direct_url, work_dir / "audio.m4a")
                record["audio_path"] = str(audio_p)
            return record

        dl_path = _stream_download_dropbox(direct_url, work_dir / "source.mp4", http_client_factory=http_client_factory)
        meta = probe_media(dl_path)
        if not meta["has_video"] and not meta["has_audio"]:
            raise IngestError("File Dropbox hasil download tidak valid menurut ffprobe.")
        record = {
            "source_id": source_id,
            "mode": "dropbox_downloaded",
            "url": target,
            "direct_url": direct_url,
            "local_path": str(dl_path),
            "range_supported": False,
            "duration": meta["duration_sec"],
            "fps": meta["fps"],
            "resolution": meta["resolution"],
            "width": meta["width"],
            "height": meta["height"],
            "has_video": meta["has_video"],
            "has_audio": meta["has_audio"],
        }
        if audio_only:
            record["audio_path"] = str(_extract_audio_ffmpeg(str(dl_path), work_dir / "audio.m4a"))
        return record

    # 2. YouTube
    yt_id = extract_youtube_video_id(target)
    if yt_id:
        yt_url = canonical_youtube_url(yt_id)
        base_opts: dict[str, Any] = {
            "skip_download": True,
            "quiet": True,
            "no_warnings": True,
            "nocheckcertificate": True,
            "socket_timeout": 15,
        }
        if cookies_path and cookies_path.is_file():
            base_opts["cookiefile"] = str(cookies_path)

        info: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for clients in (None, ["android", "ios", "web_embedded", "mweb", "web"]):
            opts = dict(base_opts)
            if clients is not None:
                opts["extractor_args"] = {"youtube": {"player_client": clients}}
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    res = ydl.extract_info(yt_url, download=False)
                if isinstance(res, dict):
                    info = res
                    break
            except Exception as exc:
                last_exc = exc
        if info is None:
            raise IngestError(f"Gagal mengambil metadata YouTube: {last_exc}")

        formats = info.get("formats") or []
        v_fmts = [f for f in formats if f.get("vcodec") not in (None, "none") and f.get("height")]
        best_v = max(v_fmts, key=lambda f: (int(f.get("height") or 0), float(f.get("fps") or 0)), default={})
        w = int(info.get("width") or best_v.get("width") or 0)
        h = int(info.get("height") or best_v.get("height") or 0)
        fps = float(info.get("fps") or best_v.get("fps") or 0.0)
        lang = str(info.get("language") or "").split("-")[0].lower()
        has_captions = bool((info.get("subtitles") or {}) or (info.get("automatic_captions") or {}))
        record = {
            "source_id": source_id,
            "mode": "youtube",
            "video_id": yt_id,
            "url": yt_url,
            "title": str(info.get("title") or f"YouTube ({yt_id})"),
            "duration": round(float(info.get("duration") or 0.0), 3),
            "fps": round(fps, 2) if fps else 0.0,
            "resolution": f"{w}x{h}" if (w and h) else "",
            "width": w,
            "height": h,
            "language": "id" if lang == "in" else lang,
            "has_captions": has_captions,
            "cookies_path": str(cookies_path.resolve()) if (cookies_path and cookies_path.is_file()) else None,
        }
        if audio_only:
            record["audio_path"] = str(_download_youtube_audio(yt_id, work_dir, cookies_path))
        return record

    # 3. Local video/audio file (zero duplication)
    local_p = Path(target).expanduser().resolve()
    if not local_p.is_file():
        raise IngestError(f"Target input tidak ditemukan atau bukan URL yang dikenali: {target}")
    meta = probe_media(local_p)
    if not meta["has_video"] and not meta["has_audio"]:
        raise IngestError(f"File tidak memiliki stream video/audio yang valid: {local_p}")
    record = {
        "source_id": source_id,
        "mode": "local",
        "local_path": str(local_p),
        "title": local_p.stem,
        "duration": meta["duration_sec"],
        "fps": meta["fps"],
        "resolution": meta["resolution"],
        "width": meta["width"],
        "height": meta["height"],
        "has_video": meta["has_video"],
        "has_audio": meta["has_audio"],
    }
    if audio_only:
        record["audio_path"] = str(_extract_audio_ffmpeg(str(local_p), work_dir / "audio.m4a"))
    return record


def ingest_source(
    target: str,
    *,
    audio_only: bool = False,
    cookies_path: Path | None = None,
    source_id: str | None = None,
    http_client_factory: Callable[..., httpx.Client] = httpx.Client,
) -> dict[str, Any]:
    """Normalize local video, transcript-first file, Dropbox file URL, or YouTube URL into work/<source_id>/source.json."""
    trimmed = (target or "").strip()
    if not trimmed:
        raise IngestError("Target input tidak boleh kosong.")

    # Transcript-First local file
    cand_file = Path(trimmed).expanduser()
    if not trimmed.startswith(("http://", "https://")) and cand_file.is_file() and cand_file.suffix.lower() in TRANSCRIPT_EXTENSIONS:
        resolved = cand_file.resolve()
        sid = _make_source_id("tr", str(resolved), source_id)
        tr_res = import_transcript_file(resolved, sid)
        record = {
            "source_id": sid,
            "mode": "transcript_only",
            "transcript_source": str(resolved),
            "transcript_path": tr_res["transcript_path"],
            "duration": None,
            "fps": None,
            "resolution": "",
            "segment_count": tr_res["segment_count"],
            "has_timestamps": tr_res["has_timestamps"],
        }
        save_source(sid, record)
        return record

    yt_id = extract_youtube_video_id(trimmed)
    if yt_id:
        sid = slugify(source_id, max_len=48) if source_id else f"yt_{yt_id}"
    elif is_dropbox_url(trimmed):
        sid = _make_source_id("dbx", trimmed.split("?")[0], source_id)
    else:
        sid = _make_source_id("src", str(Path(trimmed).expanduser().resolve()), source_id)

    record = _build_media_source_record(
        trimmed,
        source_id=sid,
        audio_only=audio_only,
        cookies_path=cookies_path,
        http_client_factory=http_client_factory,
    )
    save_source(sid, record)
    return record


def attach_video_to_source(
    source_id: str,
    video_target: str,
    *,
    cookies_path: Path | None = None,
    http_client_factory: Callable[..., httpx.Client] = httpx.Client,
) -> dict[str, Any]:
    """Attach a video source (local, Dropbox file URL, or YouTube URL) to an existing transcript-first source_id."""
    existing = load_source(source_id)
    record = _build_media_source_record(
        video_target.strip(),
        source_id=source_id,
        audio_only=False,
        cookies_path=cookies_path,
        http_client_factory=http_client_factory,
    )
    if existing.get("transcript_path"):
        record["transcript_path"] = existing["transcript_path"]
    if existing.get("transcript_source"):
        record["transcript_source"] = existing["transcript_source"]
    save_source(source_id, record)
    return record
