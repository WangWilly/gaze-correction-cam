#!/usr/bin/env python3
"""
Gaze correction for a recorded video file.

Reads a video, redirects the speaker's eyes toward the camera on every frame,
and writes a new video. The original audio is copied back in with ffmpeg
(the imageio-ffmpeg package ships its own ffmpeg, so nothing else is needed).

Usage:
    python bin_video_file.py input.mp4
    python bin_video_file.py input.mp4 -o output.mp4 --preview
    python bin_video_file.py input.mp4 --camera-offset 0 -15 -1

Geometry (all in cm, relative to the point you were looking at, e.g. the
centre of your screen or your script/teleprompter):
    X: positive = camera is to the right of where you looked
    Y: positive = camera is BELOW where you looked (so a webcam on top of the
       screen is a negative number, e.g. -21)
    Z: depth; leave at about -1
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2

from displayers.face_predictor import (
    EyeExtractionConfig,
    MediaPipeFacePredictor,
    create_face_predictor,
)
from model_managers.gaze_corrector_v1 import CameraUserSetting, GazeCorrector


def find_ffmpeg() -> str | None:
    """Return a usable ffmpeg executable path, or None."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def parse_args():
    p = argparse.ArgumentParser(
        description="Fix eye contact in a recorded video file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("input", help="Input video file (mp4, mov, mkv, ...)")
    p.add_argument("-o", "--output", help="Output file (default: <input>_eyecontact.mp4)")
    p.add_argument(
        "--backend",
        default="mediapipe",
        choices=["mediapipe", "dlib"],
        help="Face landmark backend (default: mediapipe; dlib needs extra install)",
    )
    p.add_argument(
        "--camera-offset",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.0, -21.0, -1.0),
        help="Camera position relative to where you were looking, in cm (default: 0 -21 -1)",
    )
    p.add_argument(
        "--focal-length",
        type=float,
        default=None,
        help="Camera focal length in pixels (default: scaled from video width, ~1.0 x width)",
    )
    p.add_argument("--ipd", type=float, default=6.3, help="Distance between pupils in cm (default: 6.3)")
    p.add_argument("--start", type=float, default=0.0, help="Start at this time in seconds")
    p.add_argument("--duration", type=float, default=None, help="Only process this many seconds")
    p.add_argument("--preview", action="store_true", help="Show a live preview window (press q to stop early)")
    p.add_argument("--side-by-side", action="store_true", help="Write original and corrected side by side")
    p.add_argument("--no-audio", action="store_true", help="Do not copy the original audio")
    p.add_argument(
        "--config",
        default="./model_managers/gaze_corrector_v1_01.yaml",
        help="Gaze model config (default: ./model_managers/gaze_corrector_v1_01.yaml)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"Input file not found: {args.input}")

    output = args.output or os.path.splitext(args.input)[0] + "_eyecontact.mp4"

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(args.start * fps)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    end_frame = total
    if args.duration is not None:
        end_frame = min(total, start_frame + int(args.duration * fps))
    n_frames = max(0, end_frame - start_frame)

    print(f"Input:  {args.input}  {width}x{height} @ {fps:.2f} fps, {n_frames} frames to process")
    print(f"Output: {output}")

    # Models. Settings go to a throwaway DB so the live-camera calibration is untouched.
    if args.backend == "mediapipe":
        predictor = MediaPipeFacePredictor(image_mode=True)
    else:
        predictor = create_face_predictor(args.backend)
    db_path = os.path.join(tempfile.gettempdir(), "gaze_video_settings.db")
    corrector = GazeCorrector(config_path=args.config, db_path=db_path, setting_name="video_file")
    focal = args.focal_length or 650.0 * width / 640.0
    corrector.camera_settings = CameraUserSetting(
        focal_length=focal, ipd=args.ipd, camera_offset=tuple(args.camera_offset)
    )
    print(f"Focal length {focal:.0f}px, camera offset {tuple(args.camera_offset)} cm, IPD {args.ipd} cm")

    eye_cfg = EyeExtractionConfig()
    out_w = width * 2 if args.side_by_side else width

    # Write video-only to a temp file, then mux audio in at the end.
    tmp_dir = tempfile.mkdtemp(prefix="gaze_")
    tmp_video = os.path.join(tmp_dir, "video_only.mp4")
    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, height))
    if not writer.isOpened():
        sys.exit("Could not create the output video writer")

    corrected_frames = 0
    no_face_frames = 0
    t0 = time.time()
    i = 0
    try:
        while i < n_frames:
            ok, frame = cap.read()
            if not ok:
                break

            out = frame.copy()
            faces = predictor.list_eye_data(frame, eye_cfg)
            if faces:
                try:
                    out = corrector.apply_correction(out, faces[0], (width, height))
                    corrected_frames += 1
                except Exception:
                    # Eye box off the edge of the frame etc. Keep the original frame.
                    out = frame.copy()
                    no_face_frames += 1
            else:
                no_face_frames += 1

            if args.side_by_side:
                out = cv2.hconcat([frame, out])
            writer.write(out)

            if args.preview:
                cv2.imshow("Gaze correction (q to stop)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("\nStopped early by user")
                    break

            i += 1
            if i % 25 == 0 or i == n_frames:
                el = time.time() - t0
                rate = i / el if el else 0
                eta = (n_frames - i) / rate if rate else 0
                print(f"\r  frame {i}/{n_frames}  {rate:.1f} fps  ETA {eta/60:.1f} min   ", end="", flush=True)
    finally:
        print()
        cap.release()
        writer.release()
        corrector.close()
        if hasattr(predictor, "close"):
            predictor.close()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"Corrected {corrected_frames} frames; {no_face_frames} left as-is (no face/eyes found)")

    # Re-encode to H.264 and bring back the audio.
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", tmp_video]
        if not args.no_audio:
            cmd += ["-ss", str(args.start), "-i", args.input]
            if args.duration is not None or i < n_frames:
                cmd += ["-t", f"{i / fps:.3f}"]
            cmd += ["-map", "0:v:0", "-map", "1:a:0?"]
        cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", output]
        r = subprocess.run(cmd)
        if r.returncode == 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"Done: {output}")
            return
        print("ffmpeg failed; saving the video without audio instead")
    else:
        print("ffmpeg not found; saving the video without audio")

    shutil.move(tmp_video, output)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Done: {output}")


if __name__ == "__main__":
    main()
