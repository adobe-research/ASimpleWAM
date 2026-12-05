"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Record completed simulator actions without changing policy observations.
"""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def resolve_ffmpeg():
    """Find an FFmpeg executable with the H.264 encoder used for episode videos."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            executable = get_ffmpeg_exe()
        except (ImportError, RuntimeError) as error:
            raise RuntimeError(
                "Video inference requires FFmpeg. Install ffmpeg or run "
                "`python -m pip install imageio-ffmpeg`."
            ) from error
    executable = str(Path(executable).resolve())
    try:
        probe = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"Cannot run FFmpeg at {executable!r}.") from error
    if "libx264" not in probe.stdout:
        raise RuntimeError("FFmpeg must include the libx264 encoder for MP4 video inference.")
    return executable


class EpisodeVideo:
    """Capture an initial frame and each completed action from an existing scene."""

    def __init__(self, environment, benchmark, output_path, *, ffmpeg=None):
        if benchmark not in ("libero", "robotwin"):
            raise ValueError(f"Unsupported video benchmark: {benchmark}")
        self.environment = environment
        self.benchmark = benchmark
        requested = Path(output_path)
        self.output = requested.parent.resolve() / requested.name
        if self.output.suffix.lower() != ".mp4":
            raise ValueError("The episode video output must have an .mp4 extension.")
        self.partial = self.output.with_name(self.output.stem + ".partial.mp4")
        self.ffmpeg = ffmpeg
        self.fps = 20 if benchmark == "libero" else 10
        self._process = None
        self._stderr = None
        self._owns_partial = False
        self._entered = False
        self._active = False
        self._completed = False
        self._shape = None
        self._last_step = None
        self._frames = 0
        self._observer = None

    @property
    def metadata(self):
        height, width = self._shape[:2] if self._shape is not None else (None, None)
        return {
            "path": str(self.output),
            "fps": self.fps,
            "frames": self._frames,
            "action_steps": self._last_step if self._last_step is not None else 0,
            "width": width + width % 2 if width is not None else None,
            "height": height + height % 2 if height is not None else None,
            "camera": "agentview_image" if self.benchmark == "libero" else "observer_camera",
            "completed": self._completed,
        }

    def __enter__(self):
        if self._entered:
            raise RuntimeError("An EpisodeVideo recorder cannot be reused.")
        self._entered = True
        if self.environment.env is None:
            raise ValueError("Prepare the simulator episode before starting its video.")
        if self.output.exists() or self.output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite the episode video: {self.output}")
        self.ffmpeg = self.ffmpeg or resolve_ffmpeg()
        if self.benchmark == "robotwin":
            self._observer = self._robotwin_observer()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        # FFmpeg may overwrite only this staging file, which we reserve exclusively.
        with self.partial.open("xb"):
            pass
        self._owns_partial = True
        self._active = True
        return self

    def _robotwin_observer(self):
        cameras = getattr(self.environment.env, "cameras", None)
        observer = getattr(cameras, "observer_camera", None)
        if (
            observer is None
            or not callable(getattr(observer, "take_picture", None))
            or not callable(getattr(observer, "get_picture", None))
        ):
            raise ValueError("RoboTwin action video requires its dedicated observer_camera.")
        policy_cameras = [
            getattr(cameras, name, None) for name in ("head_camera", "left_camera", "right_camera")
        ]
        policy_cameras.extend(getattr(cameras, "static_camera_list", ()))
        if any(observer is camera for camera in policy_cameras):
            raise ValueError("RoboTwin's observer_camera must be separate from all policy cameras.")
        return observer

    def capture(self):
        """Read the current synchronized scene without requesting a policy observation."""
        if not self._active:
            raise RuntimeError("Capture frames only inside the EpisodeVideo context.")
        step = int(self.environment.steps)
        if self._last_step is None:
            if step != 0:
                raise ValueError("Start recording the initial observation at action 0.")
        elif step == self._last_step:
            return
        elif step != self._last_step + 1:
            raise ValueError("Video capture requires consecutive action steps.")
        if self.benchmark == "libero":
            frame = self.environment.current["agentview_image"][::-1, ::-1]
        else:
            # This observer is separate from the policy cameras. The existing
            # get_obs/take_action call must already have synchronized the renderer.
            self._observer.take_picture()
            color = np.asarray(self._observer.get_picture("Color"))
            if color.ndim != 3 or color.shape[2] < 3 or not np.issubdtype(color.dtype, np.floating):
                raise ValueError(
                    "RoboTwin observer Color must be a floating-point H x W x C image."
                )
            frame = (color[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
        frame = np.asarray(frame)
        if (
            frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 1
        ):
            raise ValueError("Video frames must be nonempty H x W x 3 uint8 RGB arrays.")
        if self._shape is not None and frame.shape != self._shape:
            raise ValueError("The camera image dimensions changed during the episode.")
        self._shape = frame.shape
        # Copy before the simulator can reuse its camera buffer.
        frame = np.array(frame, copy=True, order="C")
        if self._process is None:
            self._start()
        try:
            self._process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError("FFmpeg stopped while recording the episode video.") from error
        self._last_step = step
        self._frames += 1

    def _start(self):
        height, width = self._shape[:2]
        self._stderr = tempfile.TemporaryFile(dir=self.output.parent)
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.partial),
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr
            )
        except OSError as error:
            raise RuntimeError(f"Cannot start FFmpeg at {self.ffmpeg!r}.") from error

    def _finish(self):
        if self._process is None or not self._frames:
            raise ValueError("The episode produced no video frames.")
        pipe_error = None
        try:
            self._process.stdin.close()
        except (BrokenPipeError, OSError) as error:
            pipe_error = error
        try:
            code = self._process.wait(timeout=60)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "FFmpeg did not finish the episode video within 60 seconds."
            ) from error
        self._stderr.seek(0)
        details = self._stderr.read(65536).decode(errors="replace").strip()
        self._stderr.close()
        self._stderr = None
        if code or pipe_error is not None or self.partial.stat().st_size == 0:
            raise RuntimeError(
                f"FFmpeg failed to encode the episode video (exit {code}): {details}"
            ) from pipe_error

    def _abort(self):
        if self._process is not None:
            # Terminate before closing a buffered pipe that may still need flushing.
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
            try:
                self._process.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        if self._owns_partial:
            self.partial.unlink(missing_ok=True)
            self._owns_partial = False

    def __exit__(self, exc_type, exc_value, traceback):
        self._active = False
        try:
            if exc_type is not None:
                return False
            self._finish()
            # Publish a complete file atomically without replacing another writer's output.
            os.link(self.partial, self.output)
            self.partial.unlink()
            self._owns_partial = False
            self._completed = True
            return False
        finally:
            if not self._completed:
                self._abort()
