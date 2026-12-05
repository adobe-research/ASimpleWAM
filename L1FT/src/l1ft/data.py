"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Load the same LeRobot samples and transforms for all three backbones.
"""

import json
from pathlib import Path

from torch.utils.data import Dataset

from .config import RESOURCE_ROOT


def dataset_config(settings, data_root):
    """Resolve shared benchmark settings and native per-model overrides."""
    from omegaconf import OmegaConf

    data_root = Path(data_root).resolve()
    image = settings.model == "imagewam"
    config = json.loads(
        (RESOURCE_ROOT / "configs/training" / (settings.benchmark + ".json")).read_text()
    )
    config["dataset_dirs"] = [str(data_root / Path(x).name) for x in config["dataset_dirs"]]
    config["pretrained_norm_stats"] = str(settings.stats)
    config["val_set_proportion"] = 0.01 if settings.benchmark == "libero" else 0.0
    config["num_frames"] = settings.horizon + 1
    config["endpoint_frames_only"] = image
    config["action_video_freq_ratio"] = 1 if image else 4
    config["context_len"] = settings.context_length
    processor = config["processor"]
    processor["num_obs_steps"] = settings.horizon + 1
    processor["image_obs_steps"] = 2 if image else settings.horizon + 1
    if not image:
        config["video_augmentation"] = None
    if settings.benchmark == "robotwin":
        config["robotwin_camera_layout"] = "compact_288x256" if image else "legacy_384x320"
        config["video_size"] = [288, 256] if image else [384, 320]
        if image:
            path = data_root / "robotwin2.0/nonidle_ranges.json"
            if not path.is_file():
                raise FileNotFoundError(f"Run the native non-idle preprocessing first: {path}")
            config["nonidle_filter_path"] = str(path)
        else:
            config["nonidle_filter_path"] = None
    return OmegaConf.to_container(OmegaConf.create(config), resolve=True)


class TrainingDataset(Dataset):
    """Use the native loader, bypassing its outer random-sample fallback."""

    def __init__(self, settings, data_root, output):
        from hydra.utils import instantiate
        from imagewam.utils.misc import register_work_dir

        register_work_dir(str(output))
        self.native = instantiate(dataset_config(settings, data_root))

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        return self.native._get(int(index))
