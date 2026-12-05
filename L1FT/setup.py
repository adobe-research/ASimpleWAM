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


class BuildPy(build_py):
    """Bundle runtime resources while keeping one source copy in the repository."""

    def run(self):
        super().run()
        for directory, pattern in (
            ("configs", "**/*.json"),
            ("configs", "*.yaml"),
            ("assets/LIBERO/cases", "*.json.gz"),
            ("assets/RoboTwin2.0/cases", "*.json.gz"),
        ):
            for source in Path(directory).glob(pattern):
                target = Path(self.build_lib) / "l1ft/_resources" / source
                self.mkpath(str(target.parent))
                self.copy_file(str(source), str(target))


vendor = ("fastwam", "imagewam", "fasterwam", "flux2")
setup(
    packages=find_packages("src") + find_packages("third_party"),
    package_dir={"": "src", **{name: "third_party/" + name for name in vendor}},
    package_data={name: ["LICENSE*"] for name in vendor},
    cmdclass={"build_py": BuildPy},
)
