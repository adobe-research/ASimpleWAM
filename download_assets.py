"""
Copyright © 2026 Adobe Inc. and its licensors. All rights reserved.

This file constitutes Licensed Materials under the Adobe Research License.
Use is limited to noncommercial research purposes.
See the LICENSE file at the project root for the complete license terms and disclaimer.

Download and verify FAR checkpoints, frozen encoders, and fixed projections.
"""


import argparse
import hashlib
import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

from far.config import BACKBONES, ROOT
from far.utils import sha256_file


MAPPED_BACKBONES = ("DINOv3-7B", "Wan2.2I2V", "MiniMaxH3FL2VA", "FLUX2Klein")


def matches_record(path, record):
    if path.stat().st_size != record["bytes"]:
        return False
    if "sha256" in record:
        return sha256_file(path) == record["sha256"]
    # Small upstream JSON files use the Git blob identity published by the Hub.
    payload = path.read_bytes()
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest() == record["git_blob_sha1"]


def generate_fixed_map(record, path):
    """Regenerate the recorded projection and install it only after exact hash verification."""
    import torch
    from safetensors.torch import save_file

    spec = record["generated_map"]
    channels = spec["channels"]
    width = 1280
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"])
    shape = (max(channels, width), min(channels, width))
    gaussian = torch.randn(shape, dtype=torch.float64, generator=generator)
    q, triangular = torch.linalg.qr(gaussian, mode="reduced")
    signs = triangular.diagonal().sign()
    signs[signs == 0] = 1
    q *= signs
    matrix = (q.T if channels < width else q * math.sqrt(channels / width)).float().contiguous()
    correction = spec.get("correction")
    if correction:
        # Recorded original float32 values repair known CPU QR rounding differences.
        value = struct.unpack("<f", struct.pack("<I", int(correction["float32_bits"], 16)))[0]
        matrix[correction["row"], correction["column"]] = value
    with tempfile.TemporaryDirectory(prefix=".far-map-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        save_file({"projection": matrix}, str(temporary))
        if not matches_record(temporary, record):
            raise ValueError(f"Generated map differs from the recorded SHA-256: {record['path']}")
        temporary.replace(path)


def install_fixed_maps(records, assets, target):
    """Place verified common projections where a backbone configuration expects them."""
    target.mkdir(parents=True, exist_ok=True)
    for record in records:
        source = assets / record["path"]
        destination = target / source.name
        if destination.exists():
            if matches_record(destination, record):
                continue
            raise FileExistsError(f"Existing asset differs from its recorded hash: {destination}")
        with tempfile.TemporaryDirectory(prefix=".far-map-copy-", dir=target) as directory:
            temporary = Path(directory) / source.name
            shutil.copyfile(source, temporary)
            if not matches_record(temporary, record):
                raise ValueError(f"Asset failed verification: {record['path']}")
            temporary.replace(destination)


def download(record, destination):
    if not any(key in record for key in ("generated_map", "derived_source", "public_source")):
        raise ValueError(f"Asset has no Hugging Face source or generation recipe: {record['path']}")
    path = destination / record["path"]
    if path.exists():
        if matches_record(path, record):
            print(f"Verified {record['path']}", flush=True)
            return
        raise FileExistsError(f"Existing asset differs from its recorded hash: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if "generated_map" in record:
        generate_fixed_map(record, path)
        print(f"Generated and verified {record['path']}", flush=True)
        return
    if "derived_source" in record:
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import save_file

        source = record["derived_source"]
        with tempfile.TemporaryDirectory(prefix=".far-derived-", dir=path.parent) as directory:
            original = Path(hf_hub_download(
                repo_id=source["repo_id"], revision=source["revision"],
                filename=source["filename"], local_dir=directory, token=False,
            ))
            if sha256_file(original) != source["source_sha256"]:
                raise ValueError(f"Source failed verification: {record['path']}")
            prefixes = tuple(source["prefixes"])
            if source.get("format") == "safetensors":
                from safetensors import safe_open

                with safe_open(str(original), framework="pt", device="cpu") as state:
                    retained = {key: state.get_tensor(key) for key in state.keys() if key.startswith(prefixes)}
            else:
                state = torch.load(original, map_location="cpu", weights_only=True, mmap=True)
                retained = {key: value for key, value in state.items() if key.startswith(prefixes)}
            if source.get("cast_float32"):
                retained = {key: value.float() if value.is_floating_point() else value for key, value in retained.items()}
            if not retained:
                raise ValueError(f"Source has no expected encoder tensors: {record['path']}")
            temporary = Path(directory) / path.name
            save_file(retained, str(temporary))
            if not matches_record(temporary, record):
                raise ValueError(f"Derived asset failed verification: {record['path']}")
            temporary.replace(path)
        print(f"Downloaded and verified {record['path']}", flush=True)
        return
    if "public_source" in record:
        from huggingface_hub import hf_hub_download

        source = record["public_source"]
        with tempfile.TemporaryDirectory(prefix=".far-download-", dir=path.parent) as directory:
            downloaded = Path(hf_hub_download(
                repo_id=source["repo_id"], revision=source["revision"],
                filename=source["filename"], local_dir=directory,
                token=None if source.get("requires_access") else False,
            ))
            if not matches_record(downloaded, record):
                raise ValueError(f"Asset failed verification: {record['path']}")
            downloaded.replace(path)
        print(f"Downloaded {record['path']}", flush=True)
        return


def main():
    parser = argparse.ArgumentParser(description='Download the released action heads, frozen encoders, and fixed projection maps.' if __doc__ is not None else None)
    parser.add_argument("--backbone", choices=(*BACKBONES, "all"), default="all",
                        help="Download one backbone or all seven (default: all).")
    parser.add_argument("--list", action="store_true", help="Show the selection without downloading.")
    parser.add_argument("--fixed-maps-only", action="store_true", help="Generate only the fixed projection maps.")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "assets/downloads.json").read_text())
    names = BACKBONES if args.backbone == "all" else [args.backbone]
    mapped_names = [name for name in names if name in MAPPED_BACKBONES]
    if args.fixed_maps_only and not mapped_names:
        parser.error("The selected backbone does not require fixed projection maps.")
    records = [] if args.fixed_maps_only else [r for name in names for r in manifest[name]]
    if mapped_names:
        records += manifest["fixed_maps"]
    heads = [] if args.fixed_maps_only else [
        record for record in json.loads((ROOT / "assets/checkpoints.json").read_text())
        if Path(record["path"]).stem in names
    ]
    print(f"{len(records) + len(heads)} files, "
          f"{sum(r['bytes'] for r in records + heads) / 1e9:.2f} GB")
    for selection, destination in ((records, ROOT / "assets"), (heads, ROOT / "ckpts")):
        for record in selection:
            if args.list:
                print((destination / record["path"]).relative_to(ROOT))
            else:
                download(record, destination)
    if not args.list:
        for name in mapped_names:
            config = json.loads((ROOT / "configs" / "LIBERO" / f"{name}.json").read_text())
            install_fixed_maps(manifest["fixed_maps"], ROOT / "assets", ROOT / config["maps_directory"])


if __name__ == "__main__":
    main()
