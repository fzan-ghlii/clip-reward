from __future__ import annotations

import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

import av
import numpy as np
import onnxruntime as ort

from engine.config import ASSETS_DIR

logger = logging.getLogger("clip_engine")

YUNET_MODEL_PATH = ASSETS_DIR / "models" / "face_detection_yunet_2026may.onnx"
ALLOWED_LAYOUTS = ("crop916", "split", "split_cam_top", "fitblur", "letterbox_portrait")
DEFAULT_YUNET_INPUT_SIZE = (320, 192)

FACECAM_PRESET_BOXES: dict[str, dict[str, float]] = {
    "top_left": {"x": 0.02, "y": 0.04, "w": 0.28, "h": 0.34},
    "top_right": {"x": 0.70, "y": 0.04, "w": 0.28, "h": 0.34},
    "bottom_left": {"x": 0.02, "y": 0.62, "w": 0.28, "h": 0.34},
    "bottom_right": {"x": 0.70, "y": 0.62, "w": 0.28, "h": 0.34},
}

_YUNET_SESSIONS: dict[str, ort.InferenceSession] = {}
_YUNET_LOCK = threading.Lock()


class FramingError(RuntimeError):
    """Raised when layout generation or YuNet face-follow analysis fails."""


def _even(value: float | int) -> int:
    return max(2, (int(round(value)) // 2) * 2)


def ensure_yunet_model(model_path: Path | None = None) -> Path:
    path = model_path or YUNET_MODEL_PATH
    if path.is_file() and path.stat().st_size > 10_000:
        return path
    raise FramingError(f"Model YuNet ONNX tidak ditemukan di: {path}")


def resolve_facecam_box(region_facecam: str | dict[str, float] | None) -> dict[str, float]:
    """Resolve facecam region preset or normalized {x, y, w, h} box."""
    if isinstance(region_facecam, str):
        cleaned = region_facecam.strip()
        if cleaned in FACECAM_PRESET_BOXES:
            return dict(FACECAM_PRESET_BOXES[cleaned])
        if cleaned.startswith("{"):
            try:
                region_facecam = json.loads(cleaned)
            except json.JSONDecodeError:
                return dict(FACECAM_PRESET_BOXES["bottom_right"])
        else:
            return dict(FACECAM_PRESET_BOXES["bottom_right"])

    if not isinstance(region_facecam, dict):
        return dict(FACECAM_PRESET_BOXES["bottom_right"])

    try:
        x = max(0.0, min(0.95, float(region_facecam["x"])))
        y = max(0.0, min(0.95, float(region_facecam["y"])))
        w = max(0.05, min(1.0 - x, float(region_facecam["w"])))
        h = max(0.05, min(1.0 - y, float(region_facecam["h"])))
    except (KeyError, TypeError, ValueError):
        return dict(FACECAM_PRESET_BOXES["bottom_right"])

    return {"x": round(x, 3), "y": round(y, 3), "w": round(w, 3), "h": round(h, 3)}


def _get_yunet_session(model_path: Path) -> ort.InferenceSession:
    key = str(model_path.resolve())
    with _YUNET_LOCK:
        cached = _YUNET_SESSIONS.get(key)
        if cached is not None:
            return cached
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(key, sess_options=opts, providers=["CPUExecutionProvider"])
        _YUNET_SESSIONS[key] = session
        return session


def _nms_faces(faces: list[dict[str, float]], iou_threshold: float) -> list[dict[str, float]]:
    if len(faces) <= 1:
        return faces
    ordered = sorted(faces, key=lambda f: f["score"], reverse=True)
    kept: list[dict[str, float]] = []
    for cand in ordered:
        cx1, cy1 = cand["x"], cand["y"]
        cx2, cy2 = cx1 + cand["w"], cy1 + cand["h"]
        cand_area = max(1e-9, cand["w"] * cand["h"])
        suppressed = False
        for k in kept:
            ix1 = max(cx1, k["x"])
            iy1 = max(cy1, k["y"])
            ix2 = min(cx2, k["x"] + k["w"])
            iy2 = min(cy2, k["y"] + k["h"])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = cand_area + max(1e-9, k["w"] * k["h"]) - inter
            if union > 0.0 and (inter / union) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def detect_faces_yunet(
    bgr_frame: np.ndarray,
    model_path: Path | None = None,
    *,
    score_threshold: float = 0.65,
    nms_threshold: float = 0.30,
    input_size: tuple[int, int] = DEFAULT_YUNET_INPUT_SIZE,
) -> list[dict[str, float]]:
    """Run YuNet ONNX inference on a BGR uint8 frame and return normalized faces."""
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError("Frame harus berbentuk (height, width, 3) BGR.")
    in_w, in_h = int(input_size[0]), int(input_size[1])
    if (in_w % 32) != 0 or (in_h % 32) != 0:
        raise ValueError("Dimensi input YuNet harus kelipatan 32.")

    src_h, src_w = bgr_frame.shape[:2]
    if src_h != in_h or src_w != in_w:
        y_idx = np.linspace(0, src_h - 1, in_h).astype(np.intp)
        x_idx = np.linspace(0, src_w - 1, in_w).astype(np.intp)
        resized = bgr_frame[np.ix_(y_idx, x_idx)]
    else:
        resized = bgr_frame

    resolved_model = ensure_yunet_model(model_path)
    session = _get_yunet_session(resolved_model)
    input_name = session.get_inputs()[0].name
    tensor = np.transpose(resized.astype(np.float32), (2, 0, 1))[None, ...]
    outputs = session.run(None, {input_name: tensor})

    detections: list[dict[str, float]] = []
    for i, stride in enumerate((8, 16, 32)):
        cols = in_w // stride
        cls_s = outputs[i][0, :, 0]
        obj_s = outputs[i + 3][0, :, 0]
        bbox = outputs[i + 6][0]
        scores = np.sqrt(np.clip(cls_s, 0.0, 1.0) * np.clip(obj_s, 0.0, 1.0))
        idxs = np.nonzero(scores >= score_threshold)[0]
        if len(idxs) == 0:
            continue

        row_idx = idxs // cols
        col_idx = idxs % cols
        cx_arr = (col_idx + bbox[idxs, 0]) * stride / in_w
        cy_arr = (row_idx + bbox[idxs, 1]) * stride / in_h
        bw_arr = np.exp(np.clip(bbox[idxs, 2], -10.0, 10.0)) * stride / in_w
        bh_arr = np.exp(np.clip(bbox[idxs, 3], -10.0, 10.0)) * stride / in_h
        sc_arr = scores[idxs]

        for cx_v, cy_v, bw_v, bh_v, sc_v in zip(cx_arr, cy_arr, bw_arr, bh_arr, sc_arr):
            bw_f, bh_f = float(bw_v), float(bh_v)
            if bw_f < 0.025 or bh_f < 0.025:
                continue
            cx_f = float(max(0.0, min(1.0, cx_v)))
            cy_f = float(max(0.0, min(1.0, cy_v)))
            detections.append(
                {
                    "cx": round(cx_f, 4),
                    "cy": round(cy_f, 4),
                    "w": round(min(1.0, bw_f), 4),
                    "h": round(min(1.0, bh_f), 4),
                    "x": round(float(max(0.0, cx_f - bw_f / 2.0)), 4),
                    "y": round(float(max(0.0, cy_f - bh_f / 2.0)), 4),
                    "score": round(float(sc_v), 4),
                }
            )

    return _nms_faces(detections, nms_threshold)


def _pick_dominant_face(
    faces: list[dict[str, float]],
    prev_face_cx: float | None,
    scene_cut: bool,
) -> dict[str, float] | None:
    if not faces:
        return None

    def _rank_score(f: dict[str, float]) -> float:
        area = f["w"] * f["h"]
        center_prior = max(0.25, 1.0 - 0.35 * abs(f["cx"] - 0.5))
        continuity = 1.25 if (not scene_cut and prev_face_cx is not None and abs(f["cx"] - prev_face_cx) <= 0.15) else 1.0
        return area * f["score"] * center_prior * continuity

    return max(faces, key=_rank_score)


def _rdp_simplify(points: list[tuple[float, float]], epsilon: float) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return list(points)
    t0, x0 = points[0]
    t1, x1 = points[-1]
    dt, dx = t1 - t0, x1 - x0
    max_err = -1.0
    split_idx = -1
    for i in range(1, len(points) - 1):
        ti, xi = points[i]
        pred = x0 + dx * ((ti - t0) / dt) if dt > 1e-6 else x0
        err = abs(xi - pred)
        if err > max_err:
            max_err = err
            split_idx = i
    if max_err > epsilon and split_idx != -1:
        return _rdp_simplify(points[: split_idx + 1], epsilon)[:-1] + _rdp_simplify(points[split_idx:], epsilon)
    return [points[0], points[-1]]


def _simplify_keyframes(raw_points: list[tuple[float, float, bool]], *, max_points: int = 48) -> list[dict[str, float]]:
    if not raw_points:
        return [{"t": 0.0, "cx": 0.5}]
    runs: list[list[tuple[float, float]]] = [[]]
    for t_val, cx_val, is_cut in raw_points:
        if is_cut and runs[-1]:
            runs.append([(t_val, cx_val)])
        else:
            runs[-1].append((t_val, cx_val))

    tol = 0.008
    deduped: list[tuple[float, float]] = []
    for _ in range(6):
        assembled: list[tuple[float, float]] = []
        for r_idx, run in enumerate(runs):
            simplified = _rdp_simplify(run, tol)
            if r_idx > 0 and assembled:
                prev_t, prev_cx = assembled[-1]
                cut_t = simplified[0][0]
                if cut_t > prev_t + 0.03 and abs(simplified[0][1] - prev_cx) > 0.015:
                    assembled.append((round(cut_t - 0.02, 3), prev_cx))
            assembled.extend(simplified)

        deduped = []
        for t_v, cx_v in assembled:
            t_r, cx_r = round(float(t_v), 3), round(float(cx_v), 4)
            if deduped and abs(t_r - deduped[-1][0]) < 1e-3:
                deduped[-1] = (t_r, cx_r)
            else:
                deduped.append((t_r, cx_r))
        if len(deduped) <= max_points:
            return [{"t": t_v, "cx": cx_v} for t_v, cx_v in deduped]
        tol *= 1.6

    step = max(1, (len(deduped) + max_points - 1) // max_points)
    capped = deduped[::step]
    if capped[-1] != deduped[-1]:
        capped[-1] = deduped[-1]
    return [{"t": t_v, "cx": cx_v} for t_v, cx_v in capped]


def smooth_face_follow_samples(
    samples: list[dict[str, Any]],
    *,
    src_w: int,
    src_h: int,
    ema_alpha: float = 0.25,
    max_pan_speed: float = 0.35,
    deadzone: float = 0.025,
    target_aspect: float = 9.0 / 16.0,
) -> dict[str, Any]:
    """Compute EMA-smoothed, velocity-clamped, scene-reset horizontal crop track."""
    half_crop = min(0.5, ((max(1, src_h) * float(target_aspect)) / max(1, src_w)) / 2.0)
    min_cx = min(0.5, half_crop)
    max_cx = max(0.5, 1.0 - half_crop)

    def _clamp_cx(val: float) -> float:
        return max(min_cx, min(max_cx, float(val)))

    frames_sampled = len(samples)
    if frames_sampled == 0:
        return {
            "frames_sampled": 0,
            "face_frames": 0,
            "face_ratio": 0.0,
            "scene_cuts": 0,
            "fallback_static": True,
            "mean_cx": 0.5,
            "keyframes": [{"t": 0.0, "cx": 0.5}],
        }

    cur_cx = 0.5
    prev_face_cx: float | None = None
    no_face_since: float | None = None
    prev_t: float | None = None
    face_frames = 0
    scene_cuts = 0
    raw_track: list[tuple[float, float, bool]] = []

    for idx, sample in enumerate(samples):
        t = float(sample.get("t", 0.0))
        dt = max(0.01, t - prev_t) if prev_t is not None else 0.13
        scene_cut = bool(sample.get("scene_cut", False))
        faces = list(sample.get("faces") or [])
        if scene_cut:
            scene_cuts += 1

        chosen = _pick_dominant_face(faces, prev_face_cx, scene_cut)
        if chosen is not None:
            face_frames += 1
            no_face_since = None
            target_cx = _clamp_cx(chosen["cx"])
            if idx == 0 or scene_cut:
                cur_cx = target_cx
            elif abs(target_cx - cur_cx) >= deadzone:
                ema_cx = cur_cx + ema_alpha * (target_cx - cur_cx)
                max_step = max_pan_speed * dt
                cur_cx = _clamp_cx(cur_cx + max(-max_step, min(max_step, ema_cx - cur_cx)))
            prev_face_cx = chosen["cx"]
        else:
            prev_face_cx = None
            if scene_cut:
                cur_cx = 0.5
                no_face_since = t
            else:
                if no_face_since is None:
                    no_face_since = t
                if (t - no_face_since) >= 1.0:
                    ema_cx = cur_cx + ema_alpha * (0.5 - cur_cx)
                    max_step = max_pan_speed * dt
                    cur_cx = _clamp_cx(cur_cx + max(-max_step, min(max_step, ema_cx - cur_cx)))

        raw_track.append((round(t, 3), round(cur_cx, 4), scene_cut))
        prev_t = t

    face_ratio = round(face_frames / max(1, frames_sampled), 3)
    fallback_static = face_frames == 0 or (face_frames < 2 and face_ratio < 0.05)
    keyframes = [{"t": 0.0, "cx": 0.5}] if fallback_static else _simplify_keyframes(raw_track)
    mean_cx = 0.5 if fallback_static else round(sum(pt[1] for pt in raw_track) / len(raw_track), 4)

    return {
        "frames_sampled": frames_sampled,
        "face_frames": face_frames,
        "face_ratio": face_ratio,
        "scene_cuts": scene_cuts,
        "fallback_static": fallback_static,
        "mean_cx": mean_cx,
        "keyframes": keyframes,
    }


def analyze_face_follow_track(
    video_path: Path,
    *,
    model_path: Path | None = None,
    sample_every: int = 4,
    ema_alpha: float = 0.25,
    max_pan_speed: float = 0.35,
    deadzone: float = 0.025,
    scene_change_mad: float = 28.0,
    score_threshold: float = 0.65,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    target_aspect: float = 9.0 / 16.0,
) -> dict[str, Any]:
    """Sample frames with PyAV, detect faces with YuNet ONNX, and compute smoothed horizontal crop track."""
    if not video_path.is_file():
        raise FramingError(f"File video tidak ditemukan: {video_path}")

    t0 = time.perf_counter()
    step_n = max(3, min(5, int(sample_every)))
    resolved_model = ensure_yunet_model(model_path)
    in_w, in_h = DEFAULT_YUNET_INPUT_SIZE
    win_start = max(0.0, float(start_sec or 0.0))
    win_end = win_start + float(duration_sec) if (duration_sec is not None and float(duration_sec) > 0.0) else None

    samples: list[dict[str, Any]] = []
    prev_thumb: np.ndarray | None = None
    src_w = 0
    src_h = 0
    fps = 30.0
    measured_duration_sec = 0.0

    container = av.open(str(video_path))
    try:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise FramingError("Stream video tidak ditemukan untuk analisis face-follow.")
        stream = video_streams[0]
        stream.codec_context.thread_type = "AUTO"
        src_w = int(stream.codec_context.width or 0)
        src_h = int(stream.codec_context.height or 0)
        fps_raw = stream.average_rate or stream.guessed_rate
        fps = round(float(fps_raw), 2) if fps_raw else 30.0
        if container.duration:
            measured_duration_sec = round(float(container.duration) / av.time_base, 2)
        elif stream.duration and stream.time_base:
            measured_duration_sec = round(float(stream.duration * stream.time_base), 2)

        if win_start > 1.0:
            try:
                container.seek(int(max(0.0, win_start - 1.0) * av.time_base))
            except av.AVError:
                pass

        frame_idx = 0
        win_frame_idx = 0
        for frame in container.decode(stream):
            raw_t = float(frame.time) if frame.time is not None else (frame_idx / max(1.0, fps))
            frame_idx += 1
            if raw_t < win_start - 1e-3:
                continue
            if win_end is not None and raw_t > win_end + 1e-3:
                break
            if (win_frame_idx % step_n) == 0:
                t_sec = max(0.0, raw_t - win_start)
                bgr = frame.reformat(width=in_w, height=in_h, format="bgr24").to_ndarray()
                thumb = bgr[::5, ::5].mean(axis=2)
                is_cut = False
                if prev_thumb is not None and float(np.mean(np.abs(thumb - prev_thumb))) >= scene_change_mad:
                    is_cut = True
                prev_thumb = thumb
                faces = detect_faces_yunet(
                    bgr,
                    resolved_model,
                    score_threshold=score_threshold,
                    input_size=(in_w, in_h),
                )
                samples.append({"t": t_sec, "faces": faces, "scene_cut": is_cut})
            win_frame_idx += 1
    finally:
        container.close()

    if win_end is not None:
        measured_duration_sec = round(float(duration_sec), 2)
    elif measured_duration_sec <= 0.0 and samples:
        measured_duration_sec = round(samples[-1]["t"] + (step_n / max(1.0, fps)), 2)

    smoothed = smooth_face_follow_samples(
        samples,
        src_w=src_w,
        src_h=src_h,
        ema_alpha=ema_alpha,
        max_pan_speed=max_pan_speed,
        deadzone=deadzone,
        target_aspect=target_aspect,
    )
    return {
        "src_w": src_w,
        "src_h": src_h,
        "fps": fps,
        "duration_sec": measured_duration_sec,
        "sample_every": step_n,
        **smoothed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_path": str(resolved_model),
    }


def _build_crop_x_expression(keyframes: list[dict[str, float]], src_w: int, crop_w: int) -> tuple[str, int]:
    max_x = max(0, src_w - crop_w)
    if max_x == 0:
        return "0", 0

    def _cx_to_px(cx: float) -> int:
        return max(0, min(max_x, int(round(cx * src_w - crop_w / 2.0))))

    pts = [(round(float(k["t"]), 3), _cx_to_px(float(k["cx"]))) for k in keyframes]
    if not pts:
        center_px = max_x // 2
        return str(center_px), center_px
    if len(pts) == 1 or len({px for _, px in pts}) == 1:
        return str(pts[0][1]), pts[0][1]

    expr = str(pts[-1][1])
    for idx in range(len(pts) - 2, -1, -1):
        t0, p0 = pts[idx]
        t1, p1 = pts[idx + 1]
        if p0 == p1 or (t1 - t0) <= 1e-4:
            seg_expr = str(p0)
        else:
            dt = round(t1 - t0, 4)
            dp = p1 - p0
            seg_expr = f"{p0}+({dp})*(t-{t0:.3f})/{dt}"
        expr = f"if(lt(t,{t1:.3f}),{seg_expr},{expr})"
    return f"max(0,min({max_x},{expr}))", pts[0][1]


def build_layout_filtergraph(
    *,
    src_w: int,
    src_h: int,
    layout: str = "crop916",
    target_w: int = 1080,
    target_h: int = 1920,
    face_follow: bool = False,
    region_facecam: str | dict[str, float] | None = "bottom_right",
    track: dict[str, Any] | None = None,
    input_label: str = "[v_trim]",
    output_label: str = "[v_layout]",
) -> dict[str, Any]:
    """Build deterministic FFmpeg filtergraph chain for crop916, split, or fitblur."""
    cleaned_layout = (layout or "crop916").strip().lower()
    if cleaned_layout not in ALLOWED_LAYOUTS:
        raise ValueError(f"Layout tidak didukung: {layout}")
    if src_w < 16 or src_h < 16:
        raise ValueError("Dimensi video sumber tidak valid.")

    out_w, out_h = _even(target_w), _even(target_h)

    if cleaned_layout == "crop916":
        target_aspect = out_w / out_h
        crop_w = _even(min(src_w, src_h * target_aspect))
        crop_h = _even(min(src_h, src_w / target_aspect))
        crop_y = max(0, (src_h - crop_h) // 2)
        center_x = max(0, (src_w - crop_w) // 2)

        using_dynamic = bool(
            face_follow and track and not track.get("fallback_static", True) and track.get("keyframes")
        )
        if using_dynamic:
            x_expr, initial_x = _build_crop_x_expression(track["keyframes"], src_w, crop_w)
        else:
            x_expr, initial_x = str(center_x), center_x

        x_arg = f"'{x_expr}'" if not x_expr.isdigit() else x_expr
        filter_str = (
            f"{input_label}setpts=PTS-STARTPTS,"
            f"crop=w={crop_w}:h={crop_h}:x={x_arg}:y={crop_y},"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1{output_label}"
        )
        return {
            "layout": cleaned_layout,
            "target_w": out_w,
            "target_h": out_h,
            "filter_complex": filter_str,
            "output_label": output_label,
            "geometry": {
                "mode": "crop916",
                "src_w": src_w,
                "src_h": src_h,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "crop_y": crop_y,
                "initial_x": initial_x,
                "face_follow_active": using_dynamic,
            },
        }

    if cleaned_layout == "letterbox_portrait":
        # Clean black top bar (hook) + portrait speaker window + black bottom bar (watermark)
        top_bar = _even(out_h * 0.154)
        bot_bar = _even(out_h * 0.184)
        win_h = out_h - top_bar - bot_bar
        win_aspect = out_w / win_h
        crop_w = _even(min(src_w, src_h * win_aspect))
        crop_h = _even(min(src_h, src_w / win_aspect))
        crop_y = max(0, (src_h - crop_h) // 2)
        center_x = max(0, (src_w - crop_w) // 2)

        using_dynamic = bool(
            face_follow and track and not track.get("fallback_static", True) and track.get("keyframes")
        )
        if using_dynamic:
            x_expr, initial_x = _build_crop_x_expression(track["keyframes"], src_w, crop_w)
        else:
            x_expr, initial_x = str(center_x), center_x

        x_arg = f"'{x_expr}'" if not x_expr.isdigit() else x_expr
        filter_str = (
            f"{input_label}setpts=PTS-STARTPTS,"
            f"crop=w={crop_w}:h={crop_h}:x={x_arg}:y={crop_y},"
            f"scale={out_w}:{win_h}:flags=lanczos,"
            f"pad={out_w}:{out_h}:0:{top_bar}:black,setsar=1{output_label}"
        )
        return {
            "layout": cleaned_layout,
            "target_w": out_w,
            "target_h": out_h,
            "filter_complex": filter_str,
            "output_label": output_label,
            "geometry": {
                "mode": "letterbox_portrait",
                "src_w": src_w,
                "src_h": src_h,
                "top_bar": top_bar,
                "bot_bar": bot_bar,
                "win_h": win_h,
                "crop_w": crop_w,
                "crop_h": crop_h,
                "crop_y": crop_y,
                "initial_x": initial_x,
                "face_follow_active": using_dynamic,
            },
        }

    if cleaned_layout == "split":
        top_h = _even(out_h * 0.60)
        bot_h = out_h - top_h
        top_aspect = out_w / top_h
        g_w = _even(min(src_w, src_h * top_aspect))
        g_h = _even(min(src_h, src_w / top_aspect))
        g_x = max(0, (src_w - g_w) // 2)
        g_y = max(0, (src_h - g_h) // 2)

        box = resolve_facecam_box(region_facecam)
        f_w = min(src_w, max(16, _even(src_w * box["w"])))
        f_h = min(src_h, max(16, _even(src_h * box["h"])))
        f_x = max(0, min(src_w - f_w, int(round(src_w * box["x"]))))
        f_y = max(0, min(src_h - f_h, int(round(src_h * box["y"]))))

        filter_str = (
            f"{input_label}setpts=PTS-STARTPTS,split=2[v_sp_g][v_sp_f];"
            f"[v_sp_g]crop={g_w}:{g_h}:{g_x}:{g_y},scale={out_w}:{top_h}:flags=lanczos[v_split_top];"
            f"[v_sp_f]crop={f_w}:{f_h}:{f_x}:{f_y},"
            f"scale={out_w}:{bot_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{bot_h}[v_split_bot];"
            f"[v_split_top][v_split_bot]vstack=inputs=2,setsar=1{output_label}"
        )
        return {
            "layout": cleaned_layout,
            "target_w": out_w,
            "target_h": out_h,
            "filter_complex": filter_str,
            "output_label": output_label,
            "geometry": {"mode": "split", "top_h": top_h, "bot_h": bot_h, "region": box},
        }

    if cleaned_layout == "split_cam_top":
        top_h = _even(out_h * 0.355)
        bot_h = out_h - top_h
        box = resolve_facecam_box(region_facecam)
        f_w = min(src_w, max(16, _even(src_w * box["w"])))
        f_h = min(src_h, max(16, _even(src_h * box["h"])))
        f_x = max(0, min(src_w - f_w, int(round(src_w * box["x"]))))
        f_y = max(0, min(src_h - f_h, int(round(src_h * box["y"]))))

        bot_aspect = out_w / bot_h
        g_w = _even(min(src_w, src_h * bot_aspect))
        g_h = _even(min(src_h, src_w / bot_aspect))
        g_x = max(0, (src_w - g_w) // 2)
        g_y = max(0, (src_h - g_h) // 2)

        filter_str = (
            f"{input_label}setpts=PTS-STARTPTS,split=2[v_sp_f][v_sp_g];"
            f"[v_sp_f]crop={f_w}:{f_h}:{f_x}:{f_y},"
            f"scale={out_w}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{top_h},eq=contrast=1.04:saturation=1.08[v_split_top];"
            f"[v_sp_g]crop={g_w}:{g_h}:{g_x}:{g_y},"
            f"scale={out_w}:{bot_h}:flags=lanczos,eq=contrast=1.06:saturation=1.12[v_split_bot];"
            f"[v_split_top][v_split_bot]vstack=inputs=2,"
            f"drawbox=x=0:y={top_h - 2}:w={out_w}:h=4:color=black@0.85:t=fill,setsar=1{output_label}"
        )
        return {
            "layout": cleaned_layout,
            "target_w": out_w,
            "target_h": out_h,
            "filter_complex": filter_str,
            "output_label": output_label,
            "geometry": {
                "mode": "split_cam_top",
                "top_h": top_h,
                "bot_h": bot_h,
                "facecam_crop": [f_x, f_y, f_w, f_h],
                "game_crop": [g_x, g_y, g_w, g_h],
            },
        }

    # fitblur
    bg_w, bg_h = _even(out_w // 3), _even(out_h // 3)
    if (src_w / src_h) >= (out_w / out_h):
        fg_w = out_w
        fg_h = min(out_h, _even(out_w * src_h / src_w))
    else:
        fg_h = out_h
        fg_w = min(out_w, _even(out_h * src_w / src_h))

    filter_str = (
        f"{input_label}setpts=PTS-STARTPTS,split=2[v_fb_bg][v_fb_fg];"
        f"[v_fb_bg]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,"
        f"crop={bg_w}:{bg_h},boxblur=12:2,scale={out_w}:{out_h}:flags=fast_bilinear,"
        f"eq=brightness=-0.06:saturation=1.1[v_bg];"
        f"[v_fb_fg]scale={fg_w}:{fg_h}:flags=lanczos[v_fg];"
        f"[v_bg][v_fg]overlay=(W-w)/2:(H-h)/2,setsar=1{output_label}"
    )
    return {
        "layout": cleaned_layout,
        "target_w": out_w,
        "target_h": out_h,
        "filter_complex": filter_str,
        "output_label": output_label,
        "geometry": {"mode": "fitblur", "fg_w": fg_w, "fg_h": fg_h},
    }
