from typing import Literal, Dict, Annotated, Union, Any
import torch
import json
from collections import defaultdict
from imagewam.utils.logging_config import get_logger

from imagewam.normalizer import (
    SingleFieldLinearNormalizer as _SingleFieldLinearNormalizer,
    load_dataset_stats_from_json as load_dataset_stats_from_json,
)

logger = get_logger(__name__)

ConstConstStr = Annotated[
    str, "format: 'const_min/const_max', where const_min and const_max give the constant range"
]
NormMode = Union[Literal["min/max", "q01/q99", "z-score"], ConstConstStr]


class LinearNormalizer:
    def __init__(
        self,
        shape_meta,
        use_stepwise_action_norm,
        default_mode: NormMode,
        exception_mode: Dict[str, Dict[str, NormMode]],
        stats: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
    ):
        super().__init__()
        self.normalizers = {"action": {}, "state": {}}
        self.stats = stats
        for field in ("action", "state"):
            prefix = "stepwise_" if field == "action" and use_stepwise_action_norm else "global_"
            for meta in shape_meta[field]:
                key = meta["key"]
                values = {
                    k.removeprefix(prefix): v
                    for k, v in stats[field][key].items()
                    if k.startswith(prefix)
                }
                mode = default_mode
                if (
                    exception_mode is not None
                    and field in exception_mode
                    and key in exception_mode[field]
                ):
                    mode = exception_mode[field][key]
                self.normalizers[field][key] = SingleFieldLinearNormalizer(values, mode)

    def get_stats(self):
        return {
            field: {key: norm.get_stats() for key, norm in self.normalizers[field].items()}
            for field in ("action", "state")
        }

    def forward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        for field in ("action", "state"):
            if field == "action" and field not in batch:
                continue
            for key, norm in self.normalizers[field].items():
                batch[field][key] = norm.forward(batch[field][key])
            self._zero_masked_dims(batch, field, field + "_dim_is_pad")
        return batch

    def backward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        for field in ("action", "state"):
            for key, norm in self.normalizers[field].items():
                batch[field][key] = norm.backward(batch[field][key])
        return batch

    @staticmethod
    def _zero_masked_dims(
        batch: Dict[str, Any], field: Literal["action", "state"], mask_key: str
    ) -> None:
        mask = batch.get(mask_key)
        if mask is None:
            return
        if len(batch[field]) != 1:
            return
        key = next(iter(batch[field]))
        x = batch[field][key]
        mask = torch.as_tensor(mask, dtype=torch.bool, device=x.device)
        if mask.ndim != 1 or mask.shape[0] != x.shape[-1]:
            raise ValueError(
                f"`{mask_key}` must be 1D with length {x.shape[-1]}, got shape {tuple(mask.shape)}"
            )
        if bool(mask.any().item()):
            x = x.clone()
            x[..., mask] = 0.0
            batch[field][key] = x


class PerEmbodimentLinearNormalizer:
    def __init__(
        self,
        shape_meta,
        use_stepwise_action_norm,
        default_mode: NormMode,
        exception_mode: Dict[str, Dict[str, NormMode]],
        stats: Dict[str, Any],
    ):
        self.shape_meta = shape_meta
        self.stats = stats
        self.normalizers = {
            embodiment: LinearNormalizer(
                shape_meta=shape_meta,
                use_stepwise_action_norm=use_stepwise_action_norm,
                default_mode=default_mode,
                exception_mode=exception_mode,
                stats=emb_stats,
            )
            for embodiment, emb_stats in stats["embodiments"].items()
        }

    def _get_embodiment(self, batch: Dict[str, Any]) -> str:
        embodiment = batch.get("embodiment")
        if isinstance(embodiment, (list, tuple)):
            if len(set(embodiment)) != 1:
                raise ValueError(
                    "Per-embodiment normalization expects a single embodiment before collation."
                )
            embodiment = embodiment[0]
        if isinstance(embodiment, torch.Tensor):
            raise ValueError(
                "Per-embodiment normalization expects string embodiment labels, not tensors."
            )
        if embodiment is None:
            if len(self.normalizers) == 1:
                return next(iter(self.normalizers))
            raise KeyError("Batch is missing `embodiment` for per-embodiment normalization.")
        embodiment = str(embodiment)
        if embodiment not in self.normalizers:
            raise KeyError(f"No normalizer stats found for embodiment {embodiment!r}.")
        return embodiment

    def get_stats(self):
        return self.stats

    def forward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        return self.normalizers[self._get_embodiment(batch)].forward(batch)

    def backward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> torch.Tensor:
        return self.normalizers[self._get_embodiment(batch)].backward(batch)


def save_dataset_stats_to_json(dataset_stats: dict, file_path: str):

    def convert_tensor(obj):
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        elif isinstance(obj, (defaultdict, dict)):
            return {k: convert_tensor(v) for k, v in dict(obj).items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_tensor(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    serializable_stats = convert_tensor(dataset_stats)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(serializable_stats, f, ensure_ascii=False, indent=2)


class SingleFieldLinearNormalizer(_SingleFieldLinearNormalizer):
    """Extend the shared inference normalizer with upstream statistics modes."""

    def __init__(self, stats, mode: NormMode = "min/max"):
        self.stats = stats
        self.mode = mode
        if mode == "q01/q99":
            values = {"min": stats["q01"], "max": stats["q99"]}
        elif mode not in ("min/max", "z-score"):
            low, high = map(float, mode.split("/"))
            values = {
                "min": torch.full_like(stats["min"], low),
                "max": torch.full_like(stats["max"], high),
            }
        else:
            values = stats
        super().__init__(values, "z-score" if mode == "z-score" else "min/max")

    def get_stats(self):
        return self.stats
