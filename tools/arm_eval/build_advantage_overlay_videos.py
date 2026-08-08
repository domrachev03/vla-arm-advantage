#!/usr/bin/env python3
"""Render synchronized two-camera ARM progress and advantage overlay videos."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1280, 720
FPS = 30
FRAMES = 300
VIEW_W, VIEW_H = 600, 450
CYAN = (97, 218, 251)
ORANGE = (255, 186, 105)
RED = (255, 107, 122)
GREEN = (105, 227, 155)
BG = (7, 16, 24)
PANEL = (13, 26, 36)
GRID = (33, 53, 67)
TEXT = (232, 241, 245)
MUTED = (141, 164, 178)

SELECTION_NOTES = {
    43: "Hardest validation case: event timing found, regression magnitude underestimated",
    46: "Held-out recovery: annotated regression localized by ARM",
    78: "Held-out multi-event recovery: two of three regressions localized",
    79: "Held-out multi-event recovery: both regressions localized despite scale drift",
    26: "Held-out clean demonstration: close monotone tracking",
    14: "Held-out clean demonstration: later completion tracked without false regression",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "Lato-Semibold.ttf" if bold else "Lato-Medium.ttf"
    path = Path("/usr/share/fonts/truetype/lato") / name
    return ImageFont.truetype(str(path), size)


F12, F14, F16, F20 = font(12), font(14), font(16, True), font(20, True)


def read_exact(stream, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        block = stream.read(size - len(chunks))
        if not block:
            raise EOFError(f"video decoder ended after {len(chunks)} of {size} bytes")
        chunks.extend(block)
    return bytes(chunks)


def decoder(path: Path, start_seconds: float) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-ss", f"{start_seconds:.6f}",
            "-i", str(path), "-frames:v", str(FRAMES), "-an", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )


def encoder(path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "medium",
            "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def advantage(values: np.ndarray, horizon: int) -> np.ndarray:
    result = np.zeros_like(values)
    result[horizon:] = values[horizon:] - values[:-horizon]
    return result


def points(values: np.ndarray, box: tuple[int, int, int, int], lo: float, hi: float):
    x0, y0, x1, y1 = box
    xs = np.linspace(x0, x1, len(values))
    ys = y1 - np.clip((values - lo) / (hi - lo), 0, 1) * (y1 - y0)
    return [(int(x), int(y)) for x, y in zip(xs, ys)]


def draw_trace(draw: ImageDraw.ImageDraw, pts, upto: int, color: tuple[int, int, int]):
    faint = tuple(int(c * 0.38) for c in color)
    draw.line(pts, fill=faint, width=2, joint="curve")
    if upto:
        draw.line(pts[: upto + 1], fill=color, width=3, joint="curve")
    x, y = pts[upto]
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=BG, width=2)


def render_episode(
    episode: dict,
    detail: dict,
    front_path: Path,
    side_path: Path,
    output_path: Path,
    poster_path: Path,
    horizon: int,
) -> None:
    episode_index = int(episode["episode_index"])
    start = episode_index * FRAMES / FPS
    gt = np.asarray(episode["gt_progress"], dtype=np.float64)
    pred = np.asarray(episode["predicted_progress"], dtype=np.float64)
    if len(gt) != FRAMES or len(pred) != FRAMES:
        raise ValueError(f"episode {episode_index}: expected {FRAMES} progress samples")
    gt_adv, pred_adv = advantage(gt, horizon), advantage(pred, horizon)
    max_adv = max(0.05, float(np.max(np.abs(np.r_[gt_adv, pred_adv]))) * 1.12)

    front, side = decoder(front_path, start), decoder(side_path, start)
    out = encoder(output_path)
    frame_size = 640 * 480 * 3
    progress_box = (88, 548, 1240, 625)
    adv_box = (88, 655, 1240, 697)
    gt_progress_pts = points(gt, progress_box, 0.0, 1.0)
    pred_progress_pts = points(pred, progress_box, 0.0, 1.0)
    gt_adv_pts = points(gt_adv, adv_box, -max_adv, max_adv)
    pred_adv_pts = points(pred_adv, adv_box, -max_adv, max_adv)

    try:
        for i in range(FRAMES):
            canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
            front_im = Image.frombytes("RGB", (640, 480), read_exact(front.stdout, frame_size))
            side_im = Image.frombytes("RGB", (640, 480), read_exact(side.stdout, frame_size))
            canvas.paste(front_im.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS), (24, 58))
            canvas.paste(side_im.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS), (656, 58))
            draw = ImageDraw.Draw(canvas, "RGB")

            draw.rectangle((24, 12, 1256, 48), fill=PANEL)
            draw.text((38, 20), f"EPISODE {episode_index:02d}  ·  {episode['split'].upper()}", font=F16, fill=TEXT)
            cohort = "FAILURE / RECOVERY" if detail["gt_regression_events"] else "NO ANNOTATED REGRESSION"
            draw.text((278, 21), cohort, font=F14, fill=RED if detail["gt_regression_events"] else GREEN)
            draw.text((680, 20), f"progress  HUMAN {gt[i]:.3f}", font=F14, fill=CYAN)
            draw.text((907, 20), f"ARM {pred[i]:.3f}", font=F14, fill=ORANGE)
            draw.text((1052, 20), f"t = {i/FPS:4.1f}s", font=F14, fill=MUTED)

            draw.rectangle((24, 58, 624, 508), outline=GRID, width=2)
            draw.rectangle((656, 58, 1256, 508), outline=GRID, width=2)
            draw.rectangle((34, 68, 92, 94), fill=(7, 16, 24))
            draw.text((45, 73), "FRONT", font=F12, fill=TEXT)
            draw.rectangle((666, 68, 718, 94), fill=(7, 16, 24))
            draw.text((677, 73), "SIDE", font=F12, fill=TEXT)

            draw.rectangle((24, 522, 1256, 708), fill=PANEL, outline=GRID, width=1)
            draw.text((38, 547), "GLOBAL\nPROGRESS", font=F12, fill=MUTED, spacing=2)
            draw.text((38, 654), f"ADVANTAGE\nΔ{horizon} / {horizon/FPS:.2f}s", font=F12, fill=MUTED, spacing=2)
            for frac in (0.0, 0.5, 1.0):
                y = int(progress_box[3] - frac * (progress_box[3] - progress_box[1]))
                draw.line((progress_box[0], y, progress_box[2], y), fill=GRID, width=1)
                draw.text((64, y - 6), f"{frac:.1f}", font=F12, fill=MUTED, anchor="ra")
            zero_y = (adv_box[1] + adv_box[3]) // 2
            draw.line((adv_box[0], zero_y, adv_box[2], zero_y), fill=(75, 94, 106), width=1)

            for event in detail["gt_regression_events"]:
                x0 = int(progress_box[0] + event["start"] / (FRAMES - 1) * (progress_box[2] - progress_box[0]))
                x1 = int(progress_box[0] + event["end"] / (FRAMES - 1) * (progress_box[2] - progress_box[0]))
                draw.rectangle((x0, progress_box[1], x1, adv_box[3]), fill=(45, 20, 30), outline=(90, 35, 48))

            draw_trace(draw, gt_progress_pts, i, CYAN)
            draw_trace(draw, pred_progress_pts, i, ORANGE)
            draw_trace(draw, gt_adv_pts, i, CYAN)
            draw_trace(draw, pred_adv_pts, i, ORANGE)
            cursor_x = gt_progress_pts[i][0]
            draw.line((cursor_x, progress_box[1], cursor_x, adv_box[3]), fill=(210, 220, 225), width=1)

            status_color = RED if gt_adv[i] < -0.01 else GREEN if gt_adv[i] > 0.01 else MUTED
            status = "DEGRADING" if gt_adv[i] < -0.01 else "ADVANCING" if gt_adv[i] > 0.01 else "STABLE"
            draw.text((925, 629), f"HUMAN Δ {gt_adv[i]:+.3f}", font=F14, fill=CYAN)
            draw.text((1080, 629), f"ARM Δ {pred_adv[i]:+.3f}", font=F14, fill=ORANGE)
            draw.text((88, 629), status, font=F14, fill=status_color)

            if i == FRAMES // 2:
                canvas.save(poster_path, quality=88, optimize=True)
            out.stdin.write(canvas.tobytes())
    finally:
        if out.stdin:
            out.stdin.close()
        encoder_rc = out.wait()
        front_rc, side_rc = front.wait(), side.wait()
        if encoder_rc or front_rc or side_rc:
            raise RuntimeError(
                f"ffmpeg failed for episode {episode_index}: encoder={encoder_rc}, "
                f"front={front_rc}, side={side_rc}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--strict-report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", default="46,78,79,43,26,14")
    parser.add_argument("--horizon", type=int, default=7)
    args = parser.parse_args()

    artifact = json.loads(args.artifact.read_text())
    report = json.loads(args.strict_report.read_text())
    episodes = {int(x["episode_index"]): x for x in artifact["episodes"]}
    details = {int(x["episode_index"]): x for x in report["per_episode"]}
    selected = [int(x) for x in args.episodes.split(",")]
    missing = [x for x in selected if x not in episodes or x not in details]
    if missing:
        raise ValueError(f"episodes absent from artifact/report: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    front = args.dataset / "videos/observation.images.front/chunk-000/file-000.mp4"
    side = args.dataset / "videos/observation.images.side/chunk-000/file-000.mp4"
    entries = []
    for episode_index in selected:
        episode, detail = episodes[episode_index], details[episode_index]
        stem = f"episode_{episode_index:03d}_advantage_overlay"
        video_path = args.output_dir / f"{stem}.mp4"
        poster_path = args.output_dir / f"{stem}.jpg"
        print(f"Rendering episode {episode_index} -> {video_path}", flush=True)
        render_episode(episode, detail, front, side, video_path, poster_path, args.horizon)
        entries.append({
            "episode_index": episode_index,
            "split": episode["split"],
            "cohort": "regression" if detail["gt_regression_events"] else "monotone",
            "video": f"media/{video_path.name}",
            "poster": f"media/{poster_path.name}",
            "note": SELECTION_NOTES.get(episode_index, "Representative held-out episode"),
            "mae": detail["mae"],
            "gt_events": len(detail["gt_regression_events"]),
            "predicted_events": len(detail["predicted_regression_events"]),
            "matched_events": len(detail["matched_events"]),
        })

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "fps": FPS,
        "horizon_frames": args.horizon,
        "horizon_seconds": args.horizon / FPS,
        "views": ["front", "side"],
        "episodes": entries,
    }
    (args.output_dir / "overlay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
