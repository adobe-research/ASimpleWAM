"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Register the project and bundled model and data packages for installation.
"""

from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


PROJECT_ROOT = Path(__file__).resolve().parent
RESOURCE_FILES = (
    "configs/stats/libero.json",
    "configs/stats/robotwin.json",
    "configs/training/libero.json",
    "configs/training/robotwin.json",
    "assets/LIBERO/cases/libero_cases.json.gz",
    "assets/RoboTwin2.0/cases/robotwin_cases.json.gz",
    "assets/RoboTwin2.0/cases/robotwin_full_scene_orders.json.gz",
    "assets/RoboTwin2.0/compat/bottles.py",
    "assets/RoboTwin2.0/compat/simulator_files.json",
)


def project_license():
    """Use the repository license or its copy in a standalone source archive."""
    for root in (PROJECT_ROOT.parent, PROJECT_ROOT):
        source = root / "LICENSE"
        if source.is_file():
            return source
    raise FileNotFoundError("Cannot package L1FT: the project LICENSE is missing.")


def shared_resources():
    """Read the canonical checkout files or the staged standalone sdist files."""
    for root in (PROJECT_ROOT.parent, PROJECT_ROOT):
        if all((root / name).is_file() for name in RESOURCE_FILES):
            return [(root / name, Path(name)) for name in RESOURCE_FILES]
    raise FileNotFoundError(
        "Cannot package L1FT: shared benchmark configs and case archives are missing. "
        f"Expected them under {PROJECT_ROOT.parent} or {PROJECT_ROOT}."
    )


def copy_resources(command, resources, destination):
    for source, relative in resources:
        target = Path(destination) / relative
        command.mkpath(str(target.parent))
        command.copy_file(str(source), str(target))


class BuildPy(build_py):
    """Bundle runtime resources while keeping one source copy in the repository."""

    def run(self):
        resources = shared_resources()
        license_source = project_license()
        super().run()
        resources.append(
            (PROJECT_ROOT / "configs/accelerate.yaml", Path("configs/accelerate.yaml"))
        )
        copy_resources(self, resources, Path(self.build_lib) / "l1ft/_resources")
        self.copy_file(str(license_source), str(Path(self.build_lib) / "l1ft/LICENSE"))


class SDist(sdist):
    """Stage shared resources in the archive without copying them into the checkout."""

    def make_release_tree(self, base_dir, files):
        resources = shared_resources()
        license_source = project_license()
        super().make_release_tree(base_dir, files)
        copy_resources(self, resources, base_dir)
        self.copy_file(str(license_source), str(Path(base_dir) / "LICENSE"))


vendor = ("fastwam", "imagewam", "fasterwam", "flux2")
setup(
    packages=find_packages("src") + find_packages("third_party"),
    package_dir={"": "src", **{name: "third_party/" + name for name in vendor}},
    package_data={name: ["LICENSE*"] for name in vendor},
    cmdclass={"build_py": BuildPy, "sdist": SDist},
)
