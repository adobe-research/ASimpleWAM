"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Record action frames without changing policy observations or the rollout protocol.
"""

from functools import wraps
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def resolve_ffmpeg():
    """Find FFmpeg without importing optional video packages at module import."""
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
    # RoboTwin changes cwd after this probe, including when PATH entries are relative.
    executable = os.path.abspath(shutil.which(executable) or executable)
    try:
        probe = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"Cannot run FFmpeg at {executable!r}.") from error
    if "libx264" not in probe.stdout:
        raise RuntimeError("FFmpeg must include the libx264 encoder for MP4 video inference.")
    return executable


class EpisodeVideo:
    """Record one prepared simulator episode to an MP4.

    LIBERO supplies a camera image after every action. RoboTwin records its
    existing, separate observer camera after each action has synchronized the
    scene to the renderer. No policy-camera capture, observation, lighting
    update or physics step is added by recording.
    """

    def __init__(self, simulator, benchmark, output_path, *, ffmpeg=None):
        if benchmark not in ("LIBERO", "RoboTwin2.0"):
            raise ValueError(f"Unsupported video benchmark: {benchmark}")
        self.simulator = simulator
        self.benchmark = benchmark
        self.output = Path(output_path).resolve()
        if self.output.suffix.lower() != ".mp4":
            raise ValueError("The episode video output must have an .mp4 extension.")
        self.partial = self.output.with_name(self.output.stem + ".partial.mp4")
        self.ffmpeg = ffmpeg
        self.fps = 20 if benchmark == "LIBERO" else 10
        self._patches = []
        self._process = None
        self._stderr = None
        self._owns_partial = False
        self._entered = False
        self._published = False
        self._last_frame = None
        self._last_source = None
        self._shape = None
        self._action_steps = 0
        self._source_steps = []
        self._encoded_sources = set()
        self._encoded_frames = 0
        self._observer_camera = None

    @property
    def metadata(self):
        height, width = self._shape[:2] if self._shape is not None else (None, None)
        last_step = self._source_steps[-1] if self._source_steps else None
        return {
            "path": str(self.output),
            "fps": self.fps,
            "encoded_frames": self._encoded_frames,
            "observed_frames": len(self._encoded_sources),
            "held_frames": self._encoded_frames - len(self._encoded_sources),
            "captured_observations": len(self._source_steps),
            "source_frame_steps": list(self._source_steps),
            "last_observed_step": last_step,
            "action_steps": self._action_steps,
            "terminal_frame_observed": last_step == self._action_steps if last_step is not None else False,
            "sampling": "every_action",
            "camera": "agentview_image" if self.benchmark == "LIBERO" else "observer_camera",
            "source_width": width,
            "source_height": height,
            "width": width + width % 2 if width is not None else None,
            "height": height + height % 2 if height is not None else None,
            "completed": self._published,
        }

    def __enter__(self):
        if self._entered:
            raise RuntimeError("An EpisodeVideo recorder cannot be reused.")
        self._entered = True
        if self.simulator.env is None:
            raise ValueError("Prepare the simulator episode before starting its video.")
        if self.output.exists():
            raise FileExistsError(f"Refusing to overwrite the episode video: {self.output}")
        self.ffmpeg = self.ffmpeg or resolve_ffmpeg()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        # Reserve our staging file exclusively; an interrupted earlier run is
        # never overwritten. FFmpeg may overwrite only this file that we own.
        with self.partial.open("xb"):
            pass
        self._owns_partial = True
        try:
            if self.benchmark == "LIBERO":
                self._observe(self.simulator.observation["agentview_image"][::-1, ::-1], 0)
                self._write(self._last_frame, self._last_source)
                original = self.simulator.env.step

                @wraps(original)
                def step(*args, **kwargs):
                    result = original(*args, **kwargs)
                    self._action_steps += 1
                    self._observe(result[0]["agentview_image"][::-1, ::-1], self._action_steps)
                    self._write(self._last_frame, self._last_source)
                    return result

                self._patch("step", step)
            else:
                env = self.simulator.env
                if int(env.take_action_cnt) != 0:
                    raise ValueError("Start recording a freshly prepared RoboTwin episode at action 0.")
                self._observer_camera = self._robotwin_observer(env)
                original_obs, original_action = env.get_obs, env.take_action

                @wraps(original_obs)
                def get_obs(*args, **kwargs):
                    result = original_obs(*args, **kwargs)
                    if self._last_source is None:
                        if int(env.take_action_cnt) != 0:
                            raise ValueError("RoboTwin must provide its initial observation before the first action.")
                        # Wait for the original observation to synchronize the
                        # initial scene; never add get_obs() or _update_render().
                        self._record_observer(0)
                    return result

                @wraps(original_action)
                def take_action(*args, **kwargs):
                    before = int(env.take_action_cnt)
                    result = original_action(*args, **kwargs)
                    after = int(env.take_action_cnt)
                    if after < before:
                        raise ValueError("RoboTwin's action counter moved backwards during recording.")
                    if after - before > 1:
                        raise ValueError("RoboTwin skipped action counters; intermediate video frames are unavailable.")
                    if after > before:
                        if self._last_source is None:
                            raise ValueError("RoboTwin executed an action before providing its initial observation.")
                        # Both native return paths have already synchronized
                        # the scene. Capture only the independent observer;
                        # never touch the head/wrist cameras or cached now_obs.
                        self._record_observer(after)
                    self._action_steps = after
                    return result

                self._patch("get_obs", get_obs)
                self._patch("take_action", take_action)
            return self
        except BaseException:
            self._restore()
            self._abort()
            raise

    @staticmethod
    def _robotwin_observer(env):
        cameras = getattr(env, "cameras", None)
        observer = getattr(cameras, "observer_camera", None)
        if observer is None or not callable(getattr(observer, "take_picture", None)) or not callable(
            getattr(observer, "get_picture", None)
        ):
            raise ValueError("RoboTwin action video requires its dedicated observer_camera.")
        policy_cameras = [getattr(cameras, name, None) for name in ("left_camera", "right_camera")]
        policy_cameras.extend(getattr(cameras, "static_camera_list", ()))
        if any(observer is camera for camera in policy_cameras):
            raise ValueError("RoboTwin's observer_camera must be separate from all policy cameras.")
        return observer

    def _record_observer(self, step):
        # SAPIEN keeps a renderer/frame counter per camera. This dedicated
        # camera is excluded from RoboTwin's policy update_picture() calls.
        self._observer_camera.take_picture()
        rgba = np.asarray(self._observer_camera.get_picture("Color"))
        if rgba.ndim != 3 or rgba.shape[2] < 3 or not np.issubdtype(rgba.dtype, np.floating):
            raise ValueError("RoboTwin observer Color must be a floating-point H x W x C image (C >= 3).")
        rgb = (rgba[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
        self._observe(rgb, step)
        self._write(self._last_frame, self._last_source)

    def _patch(self, name, replacement):
        env = self.simulator.env
        had_instance_value = name in vars(env)
        old_value = vars(env).get(name)
        setattr(env, name, replacement)
        self._patches.append((env, name, had_instance_value, old_value))

    def _restore(self):
        while self._patches:
            env, name, had_instance_value, old_value = self._patches.pop()
            if had_instance_value:
                setattr(env, name, old_value)
            else:
                delattr(env, name)

    def _observe(self, frame, step):
        array = np.asarray(frame)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) < 1:
            raise ValueError("Video observations must be nonempty H x W x 3 uint8 RGB arrays.")
        if self._shape is not None and array.shape != self._shape:
            raise ValueError("The camera image dimensions changed during the episode.")
        self._shape = array.shape
        # Simulator buffers may be reused or changed by the next action.
        self._last_frame = np.array(array, copy=True, order="C")
        self._last_source = len(self._source_steps)
        self._source_steps.append(step)

    def _start(self):
        height, width = self._shape[:2]
        self._stderr = tempfile.TemporaryFile(dir=self.output.parent)
        command = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(self.fps), "-i", "pipe:0", "-an",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
            "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.partial),
        ]
        try:
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr,
            )
        except OSError as error:
            raise RuntimeError(f"Cannot start FFmpeg at {self.ffmpeg!r}.") from error

    def _write(self, frame, source):
        if frame is None:
            raise ValueError("RoboTwin executed an action before providing a camera observation.")
        if self._process is None:
            self._start()
        try:
            self._process.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError("FFmpeg stopped while recording the episode video.") from error
        self._encoded_frames += 1
        self._encoded_sources.add(source)

    def _finish(self):
        if self._process is None or not self._encoded_frames:
            raise ValueError("The episode produced no video frames.")
        pipe_error = None
        try:
            self._process.stdin.close()
        except (BrokenPipeError, OSError) as error:
            pipe_error = error
        try:
            code = self._process.wait(timeout=60)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("FFmpeg did not finish the episode video within 60 seconds.") from error
        self._stderr.seek(0)
        details = self._stderr.read(65536).decode(errors="replace").strip()
        self._stderr.close()
        self._stderr = None
        if code or pipe_error is not None or self.partial.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg failed to encode the episode video (exit {code}): {details}") from pipe_error

    def _abort(self):
        if self._process is not None:
            # Terminate first: closing a buffered pipe can otherwise block
            # while flushing to an encoder that has stopped reading input.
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
        try:
            self._restore()
            if exc_type is not None:
                return False
            self._finish()
            # Hard linking publishes a complete file atomically and fails if a
            # concurrent writer created the destination. replace() would clobber it.
            os.link(self.partial, self.output)
            self.partial.unlink()
            self._owns_partial = False
            self._published = True
            return False
        finally:
            if not self._published:
                self._abort()
