"""Bundle the shared RoboTwin fix in FAR wheels and source distributions.

Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.
This file constitutes Licensed Materials under the Adobe Research License.
See the LICENSE file at the project root for the complete license terms.
"""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist


ROOT = Path(__file__).resolve().parent
RELATIVE = Path("assets/RoboTwin2.0/compat")
FILES = ("bottles.py", "simulator_files.json")


def project_license():
    """Use the repository license or its copy in a standalone source archive."""
    for root in (ROOT.parent, ROOT):
        source = root / "LICENSE"
        if source.is_file():
            return source
    raise FileNotFoundError("Cannot package FAR: the project LICENSE is missing.")


def shared_fix():
    for root in (ROOT.parent, ROOT):
        directory = root / RELATIVE
        if all((directory / name).is_file() for name in FILES):
            return directory
    raise FileNotFoundError("Cannot package FAR: shared RoboTwin preparation files are missing.")


def copy_fix(command, source, destination):
    command.mkpath(str(destination))
    for name in FILES:
        command.copy_file(str(source / name), str(destination / name))


class BuildPy(build_py):
    def run(self):
        source = shared_fix()
        license_source = project_license()
        super().run()
        copy_fix(self, source, Path(self.build_lib) / "far/benchmarks/compat/_shared")
        self.copy_file(str(license_source), str(Path(self.build_lib) / "far/LICENSE"))


class SDist(sdist):
    def make_release_tree(self, base_dir, files):
        source = shared_fix()
        license_source = project_license()
        super().make_release_tree(base_dir, files)
        copy_fix(self, source, Path(base_dir) / RELATIVE)
        self.copy_file(str(license_source), str(Path(base_dir) / "LICENSE"))


setup(cmdclass={"build_py": BuildPy, "sdist": SDist})
