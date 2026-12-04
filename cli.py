from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from engine.config import load_campaign
from engine.ingest import IngestError, ingest_source
from engine.render import render_plan
from engine.transcribe import transcribe_source


def _configure_logging() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Open-Source Agent-Driven Clip Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest YouTube URL, Dropbox file URL, local video, or transcript file")
    p_ing.add_argument("target", help="URL YouTube/Dropbox atau path file lokal")
    p_ing.add_argument("--audio-only", action="store_true", help="Ekstrak/unduh audio saja untuk tahap screening")
    p_ing.add_argument("--cookies", type=Path, default=None, help="Path ke cookies.txt (Netscape) untuk YouTube")
    p_ing.add_argument("--source-id", type=str, default=None, help="ID sumber kustom")

    p_tr = sub.add_parser("transcribe", help="Jalankan transkripsi Pass 1 atau impor file .srt/.vtt/.txt/.json")
    p_tr.add_argument("source_id", help="ID sumber hasil ingest")
    p_tr.add_argument("--lang", type=str, default=None, help="Kode bahasa (en|id)")
    p_tr.add_argument("--backend", choices=["auto", "groq", "local"], default="auto", help="Backend transkripsi")
    p_tr.add_argument("--model", type=str, default="small", help="Model faster-whisper lokal (tiny|base|small|medium)")
    p_tr.add_argument("--import", dest="import_path", type=Path, default=None, help="Impor file transkrip .srt/.vtt/.txt/.json")

    p_ren = sub.add_parser("render", help="Render klip dari plan.json + campaign YAML + QC otomatis")
    p_ren.add_argument("--source", required=True, help="ID sumber hasil ingest")
    p_ren.add_argument("--campaign", type=str, default=None, help="Path atau nama campaign YAML")
    p_ren.add_argument("--plan", required=True, type=Path, help="Path ke plan.json")
    p_ren.add_argument("--video", type=str, default=None, help="Override/attach URL atau path video untuk source transcript-only")
    p_ren.add_argument("--override", action="append", default=[], help="Override key=val (bisa diulang)")
    p_ren.add_argument("--clip", type=str, default=None, help="Render satu clip berdasarkan slug/title")
    p_ren.add_argument("--backend", choices=["auto", "groq", "local"], default="auto", help="Backend word-level Pass 2")
    p_ren.add_argument("--model", type=str, default="small", help="Model faster-whisper lokal Pass 2")

    p_ins = sub.add_parser("inspect-brief", help="Pratinjau konfigurasi campaign YAML + override")
    p_ins.add_argument("--campaign", type=str, default=None, help="Path atau nama campaign YAML")
    p_ins.add_argument("--override", action="append", default=[], help="Override key=val (bisa diulang)")

    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "ingest":
            res = ingest_source(
                args.target,
                audio_only=args.audio_only,
                cookies_path=args.cookies,
                source_id=args.source_id,
            )
            _print_json(res)
            return 0

        if args.command == "transcribe":
            res = transcribe_source(
                args.source_id,
                lang=args.lang,
                backend=args.backend,
                model=args.model,
                import_path=args.import_path,
            )
            _print_json(res)
            return 0

        if args.command == "render":
            res = render_plan(
                source_id=args.source,
                campaign_path=args.campaign,
                plan_path=args.plan,
                overrides=args.override,
                video_override=args.video,
                clip_filter=args.clip,
                transcribe_backend=args.backend,
                whisper_model=args.model,
            )
            _print_json(res)
            return 0 if res.get("all_qc_passed", False) else 2

        if args.command == "inspect-brief":
            cfg = load_campaign(args.campaign, overrides=args.override)
            _print_json(cfg)
            return 0

    except IngestError as exc:
        err_payload = {"error": str(exc), **exc.payload}
        _print_json(err_payload)
        return 1
    except Exception as exc:
        _print_json({"error": str(exc), "type": type(exc).__name__})
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
