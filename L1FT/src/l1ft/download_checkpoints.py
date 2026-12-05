"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Download the six release model and fixed-noise pairs.
"""

import argparse

from .config import BENCHMARKS, MODELS, ROOT, Settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the six released model and fixed-noise pairs to ckpts/.")
    parser.parse_args(argv)

    from huggingface_hub import snapshot_download

    directory = ROOT / "ckpts"
    snapshot_download(
        "haodongli/L1FT",
        revision="10b93f1a738186654d4cde557593cb954fbc9693",
        local_dir=directory,
        allow_patterns=[
            Settings(model, benchmark)
            .checkpoint.with_name(filename)
            .relative_to(directory)
            .as_posix()
            for benchmark in BENCHMARKS
            for model in MODELS
            for filename in ("model.pt", "fixed_noise.pt")
        ],
    )


if __name__ == "__main__":
    main()
