"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Download and prepare native LIBERO or RoboTwin HDF5 demonstrations for training.
"""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from zipfile import ZipFile

import h5py
import numpy as np
from PIL import Image
import torch

from far.config import BENCHMARKS, ROOT
from far.preprocessing import preprocess


def extract_hdf5(archive, destination, source):
    """Publish complete HDF5-only archives; keep clean/random episodes separate."""
    archive, destination = Path(archive), Path(destination)
    receipt = destination / ".source.json"
    with ZipFile(archive) as zipped:
        members = {}
        for member in zipped.infolist():
            path = PurePosixPath(member.filename)
            if member.is_dir() or path.suffix not in (".hdf5", ".h5"):
                continue
            if (path.is_absolute() or ".." in path.parts or "\\" in member.filename
                    or stat.S_ISLNK(member.external_attr >> 16) or path in members):
                raise ValueError(f"Invalid HDF5 archive member: {member.filename}")
            members[path] = member
        if not members:
            raise ValueError(f"No HDF5 demonstrations in {archive}")
        if destination.exists():
            expected = {path: member.file_size for path, member in members.items()}
            actual = {PurePosixPath(path.relative_to(destination).as_posix()): path.stat().st_size
                      for path in destination.rglob("*") if path.suffix in (".hdf5", ".h5") and path.is_file()}
            saved_source = json.loads(receipt.read_text()) if receipt.is_file() else None
            if isinstance(saved_source, dict):
                saved_source.pop("revision", None)  # Accept receipts from the previous downloader.
            if saved_source == source and actual == expected:
                return
            raise FileExistsError(f"Incomplete or different dataset archive at {destination}")

        # Staging is outside the episodes tree scanned by prepare_dataset.
        with tempfile.TemporaryDirectory(prefix=".extract-", dir=archive.parent) as temporary:
            staged = Path(temporary) / "episodes"
            staged.mkdir()
            for path, member in members.items():
                target = staged / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as incoming, target.open("xb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
            (staged / ".source.json").write_text(json.dumps(source) + "\n")
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(destination)


def download_demonstrations(benchmark, directory):
    """Download native data, including both RoboTwin training domains."""
    from huggingface_hub import snapshot_download

    directory = Path(directory)
    source = json.loads((ROOT / "assets/datasets.json").read_text())[benchmark]
    tasks = json.loads((ROOT / "assets" / benchmark / "tasks.json").read_text())
    archives = [f"dataset/{task}/{name}" for task in tasks for name in source.get("archives", [])]
    print(f"Downloading {benchmark} demonstrations (~{source['download_bytes'] / 1e9:.0f} GB) "
          f"to {directory}", flush=True)
    downloaded = Path(snapshot_download(
        repo_id=source["repo_id"], repo_type="dataset",
        allow_patterns=archives or source["allow_patterns"], local_dir=directory / "downloads", token=False,
    ))
    if not archives:
        cases = json.loads((ROOT / "assets/LIBERO/cases/libero.json").read_text())["cases"]
        expected = {case["task_name"] for case in cases}
        files = list(downloaded.rglob("*.hdf5"))
        if len(files) != len(expected) or {path.stem.removesuffix("_demo") for path in files} != expected:
            raise FileNotFoundError("Downloaded LIBERO data is incomplete; rerun with network access to finish downloading.")
        return downloaded
    for relative in archives:
        archive = downloaded / relative
        target = directory / "episodes" / archive.parent.name / archive.stem
        extract_hdf5(archive, target, {"repo_id": source["repo_id"], "archive": relative})
    return directory / "episodes"


def read_rgb(dataset, start, stop):
    """Read RGB arrays or RoboTwin's per-frame encoded JPEG bytes."""
    frames = dataset[start:stop]
    if frames.ndim == 4 and frames.shape[-1] == 3:
        return np.asarray(frames, dtype=np.uint8)
    return np.stack([np.array(Image.open(io.BytesIO(bytes(frame))).convert("RGB")) for frame in frames])


def episodes(file, benchmark):
    """LIBERO stores numbered demos per file; RoboTwin stores one episode."""
    if benchmark == "LIBERO":
        for name in sorted(file["data"], key=lambda name: int(name.rsplit("_", 1)[-1])):
            yield file["data"][name]
    else:
        yield file


def convert_episode(group, benchmark, destination, upright=False):
    """Save BF16 image bits and float32 actions, preserving every source frame."""
    if benchmark == "LIBERO":
        cameras = [group["obs"][name] for name in ("agentview_rgb", "eye_in_hand_rgb")]
        actions = np.asarray(group["actions"], dtype=np.float32)
        # Native simulator: +1 closed, -1 open. FAR: 0 closed, 1 open.
        actions[:, -1] = (1 - actions[:, -1]) / 2
    else:
        cameras = [group["observation"][name]["rgb"]
                   for name in ("head_camera", "left_camera", "right_camera")]
        actions = np.asarray(group["joint_action/vector"], dtype=np.float32)
    dimensions = 7 if benchmark == "LIBERO" else 14
    if actions.ndim != 2 or actions.shape[1] != dimensions or not np.isfinite(actions).all():
        raise ValueError("Expected finite native actions with the benchmark's action dimension.")
    if not len(actions) or any(len(camera) != len(actions) for camera in cameras):
        raise ValueError("Camera and action episode lengths differ or are empty.")

    destination.mkdir(parents=True, exist_ok=False)
    images = np.lib.format.open_memmap(destination / "images.npy", mode="w+", dtype=np.uint16,
                                       shape=(len(actions), 3, 224, 224))
    for start in range(0, len(actions), 32):
        stop = min(start + 32, len(actions))
        rgb = [read_rgb(camera, start, stop) for camera in cameras]
        if benchmark == "LIBERO" and not upright:
            rgb = [np.ascontiguousarray(camera[:, ::-1, ::-1]) for camera in rgb]
        tensors = [torch.from_numpy(camera).permute(0, 3, 1, 2) for camera in rgb]
        images[start:stop] = preprocess(tensors, benchmark).view(torch.uint16).numpy()
    images.flush()
    np.save(destination / "actions.npy", actions)
    return len(actions)


def prepare_dataset(data, output, benchmark, upright=False):
    """Convert files in sorted order and index episodes using released task IDs."""
    data, output = Path(data), Path(output)
    if (output / "episodes.json").exists():
        raise FileExistsError("The output already contains a prepared dataset.")
    task_ids = json.loads((ROOT / "assets" / benchmark / "tasks.json").read_text())
    if benchmark == "LIBERO":
        cases = json.loads((ROOT / "assets/LIBERO/cases/libero.json").read_text())["cases"]
        task_ids = {case["task_name"]: task_ids[case["instruction"]] for case in cases}
    files = sorted(set(data.rglob("*.hdf5")) | set(data.rglob("*.h5")))
    if not files:
        raise FileNotFoundError("No HDF5 demonstrations found.")

    records = []
    for path in files:
        candidates = [path.stem.removesuffix("_demo"), *reversed(path.parts[:-1])]
        task = next((name for name in candidates if name in task_ids), None)
        if task is None:
            raise ValueError(f"Cannot identify the trained task for {path}")
        with h5py.File(path, "r") as file:
            for group in episodes(file, benchmark):
                relative = f"episode_{len(records):06d}"
                frames = convert_episode(group, benchmark, output / relative, upright)
                records.append({"path": relative, "frames": frames, "task_id": task_ids[task]})
        print(f"{path.name}: {len(records)} episodes prepared", flush=True)
    manifest = {"benchmark": benchmark, "episodes": records}
    (output / "episodes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Download and prepare training demonstrations under data/.")
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--data", type=Path, help="Existing native HDF5 directory; omit to download under data/raw/.")
    parser.add_argument("--output", type=Path, help="Prepared cache directory (default: data/libero or data/robotwin).")
    parser.add_argument("--libero-images-upright", action="store_true",
                        help="Use only when input LIBERO images are already rotated by 180 degrees.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    name = "libero" if args.benchmark == "LIBERO" else "robotwin"
    output = args.output if args.output is not None else ROOT / "data" / name
    data = args.data
    if data is None:
        if (output / "episodes.json").exists():
            raise FileExistsError("The output already contains a prepared dataset.")
        data = download_demonstrations(args.benchmark, ROOT / "data/raw" / name)
    prepare_dataset(data, output, args.benchmark, args.libero_images_upright)


if __name__ == "__main__":
    main()
