from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.config import OUTPUT_DIR, WORK_DIR, load_campaign, probe_media
from engine.framing import ensure_yunet_model
from engine.ingest import IngestError, ingest_source, is_dropbox_folder_url, normalize_dropbox_file_url
from engine.pacing import compute_jumpcut_plan, remap_track_for_keep_segments, remap_words_for_keep_segments
from engine.qc import measure_output_loudness, run_qc
from engine.subtitle_ass import build_ass_karaoke
from engine.transcribe import parse_srt_or_vtt, parse_txt_transcript


def _make_minimal_png(path: Path, width: int = 64, height: int = 64) -> Path:
    """Write a valid RGBA PNG without requiring Pillow."""
    raw_row = b"\x00" + (b"\xff\x30\x30\xff" * width)
    raw_data = raw_row * height

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_data))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)
    return path


class UnitTests(unittest.TestCase):
    def test_campaign_load_and_overrides(self) -> None:
        cfg = load_campaign(
            None,
            overrides=[
                "video.fps=60",
                "video.fast_gpu=true",
                "audio.mode=music_1pct",
                'compliance.banned_words=["capcut","watermark"]',
            ],
        )
        self.assertEqual(cfg["video"]["fps"], 60)
        self.assertEqual(cfg["video"]["encoder"], "h264_amf")
        self.assertEqual(cfg["audio"]["mode"], "music_1pct")
        self.assertEqual(cfg["audio"]["original_volume"], 0.01)
        self.assertEqual(cfg["compliance"]["banned_words"], ["capcut", "watermark"])

    def test_dropbox_folder_rejection_and_file_url_normalization(self) -> None:
        fo_url = "https://www.dropbox.com/scl/fo/abc123/XYZ?rlkey=secret123&dl=0"
        self.assertTrue(is_dropbox_folder_url(fo_url))
        with self.assertRaises(IngestError) as ctx:
            ingest_source(fo_url)
        self.assertEqual(ctx.exception.payload.get("mode"), "dropbox_folder_unsupported")

        fi_url = "https://www.dropbox.com/scl/fi/file123/ep1.mp4?rlkey=abc&st=xyz&dl=0"
        norm = normalize_dropbox_file_url(fi_url)
        self.assertIn("rlkey=abc", norm)
        self.assertIn("st=xyz", norm)
        self.assertIn("dl=1", norm)

    def test_dropbox_html_trust_boundary_rejected(self) -> None:
        class _FakeResp:
            status_code = 206
            headers = {"content-type": "text/html; charset=utf-8", "accept-ranges": "bytes"}

        class _FakeClient:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def get(self, url, headers=None):
                return _FakeResp()

        with self.assertRaises(IngestError) as ctx:
            ingest_source(
                "https://www.dropbox.com/scl/fi/file123/ep1.mp4?rlkey=abc&dl=0",
                http_client_factory=_FakeClient,
            )
        self.assertIn("HTML", str(ctx.exception))

    def test_transcript_parsers_srt_vtt_txt(self) -> None:
        srt = (
            "1\n00:00:01,000 --> 00:00:03,500\nHello <b>world</b>!\n\n"
            "2\n00:00:04,000 --> 00:00:06,200\nSecond line.\n"
        )
        segs_srt = parse_srt_or_vtt(srt)
        self.assertEqual(len(segs_srt), 2)
        self.assertEqual(segs_srt[0]["text"], "Hello world!")
        self.assertAlmostEqual(segs_srt[0]["start"], 1.0)

        vtt = "WEBVTT\n\n00:02.500 --> 00:05.000\nTesting WebVTT\n"
        segs_vtt = parse_srt_or_vtt(vtt)
        self.assertEqual(len(segs_vtt), 1)
        self.assertAlmostEqual(segs_vtt[0]["end"], 5.0)

        txt = "[00:10] Intro hook here\n[00:15] Deep dive point\n"
        segs_txt, has_ts = parse_txt_transcript(txt)
        self.assertTrue(has_ts)
        self.assertEqual(len(segs_txt), 2)
        self.assertAlmostEqual(segs_txt[0]["end"], 15.0)

    def test_pacing_jumpcut_and_remap(self) -> None:
        words = [
            {"word": "Hello", "start": 0.2, "end": 0.8},
            {"word": "um", "start": 1.0, "end": 1.4},
            {"word": "world", "start": 2.0, "end": 2.8},
        ]
        plan = compute_jumpcut_plan(
            section_path=None,
            trim_offset=0.0,
            clip_duration=4.0,
            words=words,
            remove_silence=False,
            remove_fillers=True,
        )
        self.assertTrue(plan["applied"])
        self.assertGreater(plan["removed_sec"], 0.3)
        remapped_words = remap_words_for_keep_segments(words, plan["keep_segments"])
        self.assertEqual([w["word"] for w in remapped_words], ["Hello", "world"])
        self.assertLess(remapped_words[1]["start"], 2.0)

        track = {"mean_cx": 0.5, "keyframes": [{"t": 0.0, "cx": 0.4}, {"t": 2.2, "cx": 0.6}]}
        remapped_track = remap_track_for_keep_segments(track, plan["keep_segments"])
        self.assertEqual(remapped_track["keyframes"][0]["t"], 0.0)
        self.assertLess(remapped_track["keyframes"][-1]["t"], 2.2)

    def test_ass_builder_independent_fonts_and_escaping(self) -> None:
        words = [
            {"word": "Profit", "start": 0.1, "end": 0.5},
            {"word": "naik", "start": 0.5, "end": 0.9},
            {"word": "{200%}", "start": 0.9, "end": 1.4},
        ]
        built = build_ass_karaoke(
            words,
            clip_duration=3.0,
            caption_cfg={"enabled": True, "font": "Anton", "size": 72, "max_lines": 2},
            hook_cfg={"enabled": True, "font": "Impact", "size": 64},
            hook_text_value="Rahasia *Bisnis* Rp100jt",
        )
        ass = built["ass_content"]
        self.assertIn("Style: Karaoke,Anton,", ass)
        self.assertIn("Style: HookText,Impact,", ass)
        self.assertIn(",0,0,0,0,100,100,", ass)  # Bold=0 for single-weight display fonts
        self.assertIn("｛200%｝", ass)
        self.assertTrue(built["hook_applied"])
        self.assertTrue(built["caption_applied"])
        self.assertLessEqual(built["max_lines_observed"], 2)

    def test_yunet_model_exists(self) -> None:
        model = ensure_yunet_model()
        self.assertTrue(model.is_file())

    def test_campaign_compliance_overrides_config(self) -> None:
        cfg = load_campaign(
            None,
            overrides=[
                "language=en",
                "video.layout=fitblur",
                'compliance.required_caption_phrase="Full Episode on Sample Podcast YT"',
                'compliance.platform_mentions={"tiktok":"@sample_tt","youtube":"@sample_yt","instagram":"@sample_ig"}',
            ],
        )
        self.assertEqual(cfg["language"], "en")
        self.assertEqual(cfg["video"]["layout"], "fitblur")
        self.assertEqual(
            cfg["compliance"]["required_caption_phrase"],
            "Full Episode on Sample Podcast YT",
        )
        self.assertEqual(cfg["compliance"]["platform_mentions"]["tiktok"], "@sample_tt")
        self.assertEqual(cfg["compliance"]["platform_mentions"]["youtube"], "@sample_yt")
        self.assertEqual(cfg["compliance"]["platform_mentions"]["instagram"], "@sample_ig")

    def test_letterbox_portrait_and_bottom_center_watermark(self) -> None:
        from engine.framing import build_layout_filtergraph
        from engine.render import _watermark_overlay_expr

        cfg = load_campaign(
            None,
            overrides=[
                "video.layout=letterbox_portrait",
                "watermark.position=bottom_center",
                "duration.min_sec=30",
                "duration.max_sec=60",
            ],
        )
        self.assertEqual(cfg["video"]["layout"], "letterbox_portrait")
        self.assertEqual(cfg["watermark"]["position"], "bottom_center")
        self.assertEqual(cfg["duration"]["min_sec"], 30.0)
        self.assertEqual(cfg["duration"]["max_sec"], 60.0)

        built = build_layout_filtergraph(
            src_w=3840,
            src_h=2160,
            layout="letterbox_portrait",
            target_w=1080,
            target_h=1920,
            face_follow=False,
        )
        geo = built["geometry"]
        self.assertEqual(geo["mode"], "letterbox_portrait")
        self.assertEqual(geo["top_bar"] + geo["win_h"] + geo["bot_bar"], 1920)
        self.assertIn("pad=1080:1920:0:", built["filter_complex"])
        self.assertEqual(_watermark_overlay_expr("bottom_center", 1080, 1920), "x=(W-w)/2:y=H-h-192")


class EndToEndCLITests(unittest.TestCase):
    def test_cli_ingest_transcribe_inspect_and_render_both_modes(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        self.assertIsNotNone(ffmpeg_bin, "FFmpeg harus tersedia di PATH")

        source_id = "e2e_test_src"
        camp_normal_name = "e2e_test_normal"
        camp_1pct_name = "e2e_test_1pct"
        work_sub = WORK_DIR / source_id
        out_normal = OUTPUT_DIR / camp_normal_name
        out_1pct = OUTPUT_DIR / camp_1pct_name

        shutil.rmtree(work_sub, ignore_errors=True)
        shutil.rmtree(out_normal, ignore_errors=True)
        shutil.rmtree(out_1pct, ignore_errors=True)

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            src_mp4 = tmp / "sample_podcast.mp4"
            srt_file = tmp / "sample.srt"
            logo_png = _make_minimal_png(tmp / "logo.png")
            bgm_mp3 = tmp / "bgm.mp3"
            plan_file = tmp / "plan.json"
            camp_normal_yaml = tmp / "camp_normal.yaml"
            camp_1pct_yaml = tmp / "camp_1pct.yaml"

            # Synthesize 35s 1280x720 30fps video with 1.2s silence gaps at 10-11.2s and 22-23.2s
            # Using eval=init expression for audio amplitude envelope
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=35",
                    "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=35,"
                    "volume='if(between(t,10,11.2)+between(t,22,23.2),0,0.4)':eval=frame",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", str(src_mp4),
                ],
                check=True,
                timeout=60,
            )
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=44100:duration=10",
                    "-c:a", "libmp3lame", "-b:a", "96k", str(bgm_mp3),
                ],
                check=True,
                timeout=30,
            )

            srt_file.write_text(
                "1\n00:00:01,000 --> 00:00:09,500\nThis startup grew revenue 300 percent in one year.\n\n"
                "2\n00:00:11,500 --> 00:00:21,500\nMost founders ignore distribution until it is too late.\n\n"
                "3\n00:00:23,500 --> 00:00:33,500\nFocus on one repeatable acquisition channel first.\n",
                encoding="utf-8",
            )

            camp_normal_yaml.write_text(
                f"""name: {camp_normal_name}
language: en
duration:
  min_sec: 25
  max_sec: 45
video:
  resolution: "1080x1920"
  fps: 30
  layout: crop916
  face_follow: true
  encoder: libx264
  crf: 23
  preset: ultrafast
pacing:
  remove_silence: true
  remove_fillers: true
  min_silence_sec: 0.45
hook_text:
  enabled: true
  font: Anton
caption:
  enabled: true
  font: Anton
audio:
  mode: normal
  original_volume: 1.0
  loudness_target: -14.0
  bgm_path: "{bgm_mp3.as_posix()}"
  bgm_volume: 0.06
  ducking: true
watermark:
  enabled: true
  path: "{logo_png.as_posix()}"
  position: top_right
  scale: 0.14
  opacity: 0.85
compliance:
  required_hashtags: ["#podcast"]
  required_mentions: ["@brand"]
  banned_words: ["capcut"]
""",
                encoding="utf-8",
            )

            camp_1pct_yaml.write_text(
                f"""name: {camp_1pct_name}
language: en
duration:
  min_sec: 25
  max_sec: 45
video:
  resolution: "1080x1920"
  fps: 30
  layout: fitblur
  face_follow: false
  encoder: libx264
  crf: 23
  preset: ultrafast
pacing:
  remove_silence: false
  remove_fillers: false
audio:
  mode: music_1pct
  original_volume: 0.01
watermark:
  enabled: false
compliance:
  required_hashtags: ["#music"]
  required_mentions: []
  banned_words: ["capcut"]
""",
                encoding="utf-8",
            )

            plan_file.write_text(
                json.dumps(
                    {
                        "clips": [
                            {
                                "slug": "e2e_clip_01",
                                "start": 0.5,
                                "end": 34.0,
                                "title": "Repeatable Channel Strategy",
                                "hook_text": "How *1 Channel* Built $100K",
                                "caption": "Distribution beats product early on.",
                                "hashtags": ["#startup"],
                                "mentions": [],
                            }
                        ]
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            py = sys.executable

            def _run_cli(args: list[str]) -> dict:
                proc = subprocess.run(
                    [py, str(ROOT_DIR / "cli.py"), *args],
                    cwd=str(ROOT_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=180,
                )
                self.assertEqual(proc.returncode, 0, f"CLI failed ({args}): stdout={proc.stdout}\nstderr={proc.stderr}")
                return json.loads(proc.stdout)

            try:
                ing = _run_cli(["ingest", str(src_mp4), "--source-id", source_id])
                self.assertEqual(ing["mode"], "local")
                self.assertEqual(ing["resolution"], "1280x720")

                tr = _run_cli(["transcribe", source_id, "--import", str(srt_file), "--lang", "en"])
                self.assertEqual(tr["segment_count"], 3)

                brief = _run_cli(["inspect-brief", "--campaign", str(camp_normal_yaml), "--override", "video.fps=60"])
                self.assertEqual(brief["video"]["fps"], 60)

                # Mode A: normal (crop916 + YuNet + jumpcut + ASS + BGM ducking + 2-pass loudnorm + PNG watermark)
                res_a = _run_cli([
                    "render", "--source", source_id,
                    "--campaign", str(camp_normal_yaml),
                    "--plan", str(plan_file),
                ])
                self.assertTrue(res_a["all_qc_passed"], json.dumps(res_a, indent=2))
                clip_a = res_a["clips"][0]
                self.assertTrue(clip_a["jumpcut"]["applied"])
                mp4_a = Path(clip_a["output_mp4"])
                meta_a = Path(clip_a["meta_txt"])
                self.assertTrue(mp4_a.is_file())
                self.assertTrue(meta_a.is_file())
                self.assertIn("QC: PASS", meta_a.read_text(encoding="utf-8"))
                self.assertIn("#podcast", meta_a.read_text(encoding="utf-8"))
                self.assertIn("@brand", meta_a.read_text(encoding="utf-8"))
                probed_a = probe_media(mp4_a)
                self.assertEqual((probed_a["width"], probed_a["height"]), (1080, 1920))
                self.assertAlmostEqual(probed_a["fps"], 30.0, delta=0.5)

                # Mode B: music_1pct (fitblur + loudnorm bypassed -> audio stays very quiet, NOT -14 LUFS)
                res_b = _run_cli([
                    "render", "--source", source_id,
                    "--campaign", str(camp_1pct_yaml),
                    "--plan", str(plan_file),
                ])
                self.assertTrue(res_b["all_qc_passed"], json.dumps(res_b, indent=2))
                clip_b = res_b["clips"][0]
                mp4_b = Path(clip_b["output_mp4"])
                self.assertTrue(clip_b["qc"]["metrics"]["loudnorm_bypassed"])
                loud_b = measure_output_loudness(mp4_b)
                if loud_b["measured_lufs"] is not None:
                    self.assertLess(loud_b["measured_lufs"], -30.0)

                # Verify QC failure on banned word
                qc_fail = run_qc(
                    mp4_a,
                    load_campaign(camp_normal_yaml),
                    {"title": "Made with CapCut", "start": 0, "end": 30},
                    render_info={"loudnorm_bypassed": False},
                )
                self.assertFalse(qc_fail["passed"])
            finally:
                shutil.rmtree(work_sub, ignore_errors=True)
                shutil.rmtree(out_normal, ignore_errors=True)
                shutil.rmtree(out_1pct, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
