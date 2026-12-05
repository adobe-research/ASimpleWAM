"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Prepare native RoboTwin non-idle ranges for ImageWAM training.

LIBERO uses the already converted no-noops LeRobot datasets. This command
preserves RoboTwin episode files and terminal idle tails, writing only the
loader's keep-range JSON. The implementation is pinned to ImageWAM revision
5d4a341ed20a95cdb08f0293f3d44778b9a9e05a; see imagewam/nonidle.py and its MIT license.
"""

from imagewam.nonidle import main


if __name__ == "__main__":
    main()
