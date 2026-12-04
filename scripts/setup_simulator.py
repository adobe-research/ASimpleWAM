"""Install the recorded LIBERO simulator without replacing existing packages.

Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
This file constitutes Licensed Materials under the Adobe Research License.
See the LICENSE file at the project root for the complete license terms.
"""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "scripts/requirements-libero.txt"


class SetupError(RuntimeError):
    pass


def run(command, **kwargs):
    command = [str(value) for value in command]
    print("+ " + shlex.join(command), flush=True)
    return subprocess.run(command, check=True, **kwargs)


def git_output(directory, *arguments):
    return run(["git", "-C", directory, *arguments],
               capture_output=True, text=True).stdout.strip()


def recorded_source(benchmark):
    sources = json.loads((ROOT / "configs/benchmarks.json").read_text())
    return sources[benchmark]


def require_supported_recipe(benchmark):
    if benchmark == "RoboTwin2.0":
        source = recorded_source(benchmark)["adaptation"]
        raise SetupError(
            "RoboTwin automatic installation is not yet reproducible: the recorded "
            f"FastWAM revision {source['commit']} is unavailable from "
            f"{source['repository']}, and the original CuRobo/runtime dependency "
            "versions are not recorded. No alternate revision or latest upstream "
            "installer will be used. Use the original prepared simulator with "
            "--simulator until its source and runtime can be restored. "
            "No packages or simulator files were changed."
        )


def preflight():
    if platform.system() != "Linux" or sys.version_info[:2] != (3, 10):
        raise SetupError(
            "The LIBERO simulator recipe requires Linux and Python 3.10. "
            "Run it in your FAR Python 3.10 environment on an NVIDIA GPU host; "
            "use --dry-run to inspect the commands on another platform."
        )
    if not shutil.which("git"):
        raise SetupError("Git is required to obtain the pinned simulator source.")
    try:
        pip_version = tuple(int(part) for part in metadata.version("pip").split(".")[:2])
    except (metadata.PackageNotFoundError, ValueError):
        raise SetupError("pip >= 22.2 is required for dependency planning.") from None
    if pip_version < (22, 2):
        raise SetupError("pip >= 22.2 is required for dependency planning.")
    run([sys.executable, "-m", "pip", "check"])


def checkout_source(repository, revision, destination):
    """Fetch a new checkout, or verify an existing one without resetting it."""
    destination = Path(destination).resolve()
    if destination.exists():
        if not (destination / ".git").exists():
            raise SetupError(f"Refusing to overwrite an existing directory: {destination}")
        top = Path(git_output(destination, "rev-parse", "--show-toplevel")).resolve()
        if top != destination:
            raise SetupError(f"The simulator path is not a repository root: {destination}")
        head = git_output(destination, "rev-parse", "HEAD")
        if head != revision:
            raise SetupError(
                f"Existing checkout is at {head}, expected {revision}. "
                "It was left unchanged; choose a new --root."
            )
        if git_output(destination, "status", "--porcelain", "--untracked-files=no"):
            raise SetupError("The simulator has tracked edits; it was left unchanged.")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    # A failed fetch never leaves a half-initialized final installation path.
    with tempfile.TemporaryDirectory(prefix=".far-source-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "source"
        run(["git", "init", "--quiet", staged])
        run(["git", "-C", staged, "fetch", "--depth", "1", repository, revision])
        run(["git", "-C", staged, "checkout", "--quiet", "--detach", "FETCH_HEAD"])
        if git_output(staged, "rev-parse", "HEAD") != revision:
            raise SetupError("The fetched simulator revision differs from the recorded revision.")
        staged.rename(destination)
    return destination


def check_libero_assets(source):
    # These runtime assets are already tracked in the pinned LIBERO repository.
    # Training demonstration datasets are not needed for simulator inference.
    for name in ("bddl_files", "init_files", "assets"):
        directory = source / "libero/libero" / name
        files = [path for path in directory.rglob("*") if path.is_file()]
        if not directory.is_dir() or not files:
            raise SetupError(f"Missing LIBERO runtime assets: {directory}")
        for path in files:
            with path.open("rb") as stream:
                if stream.read(80).startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise SetupError(f"An asset is still a Git LFS pointer: {path}")
    cases = json.loads((ROOT / "assets/LIBERO/cases/libero.json").read_text())["cases"]
    checked = {}
    for case in cases:
        relative = Path(case["suite"]) / case["task_name"]
        bddl = source / "libero/libero/bddl_files" / f"{relative}.bddl"
        initial = source / "libero/libero/init_files" / f"{relative}.pruned_init"
        if not bddl.is_file() or not initial.is_file():
            raise SetupError(f"Missing task or initial-state asset for {case['case_id']}")
        if initial not in checked:
            checked[initial] = hashlib.sha256(initial.read_bytes()).hexdigest()
        if checked[initial] != case["init_file_sha256"]:
            raise SetupError(f"Initial states differ from the recorded evaluation cases: {initial}")


def normalized_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def installed_versions():
    versions = {}
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name or not distribution.version:
            raise SetupError("An installed distribution has incomplete package metadata.")
        name = normalized_name(name)
        if name in versions and versions[name] != distribution.version:
            raise SetupError(f"Multiple installed versions of {name}; use a clean FAR environment.")
        versions[name] = distribution.version
    return versions


def merge_install_plan(existing, report):
    """Reject any resolver plan that would replace an already installed version."""
    versions = dict(existing)
    for item in report["install"]:
        package = item["metadata"]
        name, version = normalized_name(package["name"]), package["version"]
        if name in existing and existing[name] != version:
            raise SetupError(
                f"Installation would replace {name} {existing[name]} with {version}; "
                "no packages were changed. Use a separate compatible FAR environment."
            )
        versions[name] = version
    return versions


def write_constraints(path, versions):
    path.write_text("".join(f"{name}=={version}\n" for name, version in sorted(versions.items())))


def install_dependencies(source, work_directory, video_only=False):
    before = installed_versions()
    constraints = work_directory / "preserve-versions.txt"
    report_path = work_directory / "pip-plan.json"
    write_constraints(constraints, before)
    command = [sys.executable, "-m", "pip", "install", "--constraint", constraints]
    if video_only:
        command += ["imageio-ffmpeg==0.6.0"]
    else:
        command += ["--editable", f"{ROOT}[video]", "--editable", source,
                    "--requirement", REQUIREMENTS]
    run([*command, "--dry-run", "--report", report_path])
    planned = merge_install_plan(before, json.loads(report_path.read_text()))
    # Lock the actual installation to the reviewed plan as well as the old versions.
    write_constraints(constraints, planned)
    run(command)
    after = installed_versions()
    changed = {name: (version, after.get(name)) for name, version in before.items()
               if after.get(name) != version}
    if changed:
        raise SetupError(f"Installed package preservation check failed: {changed}")
    run([sys.executable, "-m", "pip", "check"])
    return after


def smoke_test(source, directory, benchmark="LIBERO"):
    """Render the first recorded scene using the real adapter, without a checkpoint."""
    program = """
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
from far.benchmarks import load_benchmark
from far.config import ROOT
os.environ.setdefault("MUJOCO_GL", "egl")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable; simulator setup requires an NVIDIA GPU runtime.")
torch.set_num_threads(1)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
benchmark = sys.argv[3]
name = "libero" if benchmark == "LIBERO" else "robotwin"
manifest_path = ROOT / "assets" / benchmark / "cases" / f"{name}.json"
manifest = json.loads(manifest_path.read_text())
case = manifest["cases"][0]
orders = {}
if manifest.get("scene_orders_file"):
    orders = json.loads((manifest_path.parent / manifest["scene_orders_file"]).read_text())
simulator = load_benchmark(benchmark, Path(sys.argv[1]), Path(sys.argv[2]), orders)
try:
    simulator.prepare(case, Path(sys.argv[2]) / "episode")
    if benchmark == "LIBERO":
        frames = {key: simulator.observation[key] for key in ("agentview_image", "robot0_eye_in_hand_image")}
    else:
        observation = simulator.env.get_obs()["observation"]
        frames = {key: observation[key]["rgb"] for key in ("head_camera", "left_camera", "right_camera")}
    for camera, frame in frames.items():
        if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1 or frame.dtype != np.uint8:
            raise RuntimeError(f"Unexpected simulator camera output: {camera} {frame.shape} {frame.dtype}")
    print(f"{benchmark}: the first recorded scene initialized and all RGB cameras rendered.")
finally:
    simulator.close()
"""
    run([sys.executable, "-c", program, source, directory, benchmark])


def validate_existing_robotwin(source):
    """Check known adaptation files, not unrecorded full source/assets provenance."""
    expected = json.loads((ROOT / "far/benchmarks/compat/bottles.json").read_text())["simulator_files_sha256"]
    checked = {}
    for name, digest in expected.items():
        path = source / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SetupError(f"Existing RoboTwin adaptation does not match the recorded file: {name}")
        checked[name] = digest
    for name in ("task_config/_embodiment_config.yml", "task_config/_camera_config.yml",
                 "description/utils/generate_episode_instructions.py"):
        if not (source / name).is_file():
            raise SetupError(f"Existing RoboTwin runtime is missing {name}")
    origins = {}
    for name in ("SOURCE_ORIGIN.json", "SOURCE_READY.json"):
        path = source / name
        if path.exists():
            data = path.read_bytes()
            try:
                json.loads(data)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise SetupError(f"Invalid runtime origin record: {path}") from error
            origins[name] = hashlib.sha256(data).hexdigest()
    return {"verified_adaptation_files": checked, "origin_record_sha256": origins,
            "verification_scope": "Recorded adaptation files and a scene-render smoke test; "
                                  "full source and native dependency provenance are not established."}


def configure_existing_robotwin(source, output_root, dry_run):
    source = source.expanduser().resolve()
    checks = validate_existing_robotwin(source)
    print(f"Existing RoboTwin runtime: {source}")
    print(checks["verification_scope"])
    print("Native simulator packages and source files will not be installed or patched.")
    print("The first recorded scene must initialize and render before installing imageio-ffmpeg==0.6.0.")
    if not checks["origin_record_sha256"]:
        print("No SOURCE_ORIGIN.json / SOURCE_READY.json was found in this runtime directory.")
    if dry_run:
        return 0
    preflight()
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".far-robotwin-check-", dir=output_root) as temporary:
        temporary = Path(temporary)
        # Fail on missing assets/native dependencies before any pip mutation.
        smoke_test(source, temporary / "render-check", "RoboTwin2.0")
        versions = install_dependencies(source, temporary, video_only=True)
    (output_root / "robotwin-video-setup.json").write_text(json.dumps({
        "benchmark": "RoboTwin2.0", "simulator": str(source), "packages": versions, **checks,
    }, indent=2) + "\n")
    print(f"Existing runtime checked. Pass --simulator {shlex.quote(str(source))} to infer.py or eval.py.")
    return 0


def print_plan(source, destination):
    print(f"Simulator: LIBERO at {source['commit']}")
    print(f"Repository and bundled scene assets: {source['repository']}")
    print(f"Destination: {destination}")
    print("Runtime: current Python 3.10 environment on Linux/NVIDIA; EGL must be available.")
    print("Existing installed package versions are constrained and never silently replaced.")
    print("No training demonstrations or model checkpoints are downloaded by this command.")
    print("1. Fetch the exact revision, or verify an existing clean checkout.")
    print("2. Verify BDDL task files, initial states and simulator scene assets.")
    print("3. Resolve and install FAR[video], LIBERO and the following simulator dependencies:")
    for line in REQUIREMENTS.read_text().splitlines():
        if line and not line.startswith("#"):
            print(f"   {line}")
    print("4. Check package consistency and initialize/render the first recorded LIBERO case.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("benchmark", choices=("LIBERO", "RoboTwin2.0"))
    parser.add_argument("--root", type=Path, default=ROOT / "data/simulators",
                        help="Parent directory for simulator source and bundled assets.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the installation plan without downloads or changes.")
    parser.add_argument("--existing-runtime", type=Path,
                        help="RoboTwin only: validate an already prepared original simulator and add video support.")
    args = parser.parse_args(argv)
    try:
        if args.existing_runtime is not None:
            if args.benchmark != "RoboTwin2.0":
                parser.error("--existing-runtime is only supported for RoboTwin2.0.")
            return configure_existing_robotwin(args.existing_runtime,
                                                args.root.expanduser().resolve(), args.dry_run)
        require_supported_recipe(args.benchmark)
        source = recorded_source(args.benchmark)
        destination = args.root.expanduser().resolve() / "LIBERO"
        print_plan(source, destination)
        if args.dry_run:
            return 0
        preflight()
        checkout_source(source["repository"], source["commit"], destination)
        check_libero_assets(destination)
        with tempfile.TemporaryDirectory(prefix=".far-setup-", dir=destination.parent) as temporary:
            temporary = Path(temporary)
            versions = install_dependencies(destination, temporary)
            smoke_test(destination, temporary / "render-check")
        (destination.parent / "libero-setup.json").write_text(json.dumps({
            "benchmark": "LIBERO", "repository": source["repository"], "commit": source["commit"],
            "simulator": str(destination), "python": sys.version, "packages": versions,
            "validation": "First recorded scene initialized and RGB cameras rendered; no policy rollout.",
        }, indent=2) + "\n")
        print(f"Ready. Pass --simulator {shlex.quote(str(destination))} to infer.py or eval.py.")
        return 0
    except (SetupError, subprocess.CalledProcessError) as error:
        print(f"Simulator setup failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
