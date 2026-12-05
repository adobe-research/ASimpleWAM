# You Only Denoise Once: $L_1$ Fine-Tuning for One-Step Action Prediction in World Action Models

[![Page](https://img.shields.io/badge/Project-Page-pink?logo=googlechrome&logoColor=white)](https://haodong2000.github.io/L1FT/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)]()
[![GitHub](https://img.shields.io/github/stars/adobe-research/FarLift?style=default&label=GitHub%20★&logo=github)](https://github.com/adobe-research/FarLift)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Model-yellow)](https://huggingface.co/haodongli/L1FT)

<p>
      <a href="https://haodong2000.github.io/">Haodong Li</a>&nbsp;
      <a href="https://www.shaotengliu.com/">Shaoteng Liu</a>&nbsp;
      <a href="https://aaron-weihuang.com/">Wei Huang</a>&nbsp;
      <a href="https://stevewongv.github.io/">Tianyu Wang</a>&nbsp;
      <a href="https://chongjiange.github.io/">Chongjian Ge</a>&nbsp;
      <a href="https://ys-imtech.github.io/">Shuai Yang</a>&nbsp;
      <a href="https://scholar.google.com/citations?user=D7RZ5kYAAAAJ">Chenzhi Liu</a>&nbsp;
      <a href="https://xmz111.github.io/">Zanyi Wang</a>&nbsp;
      <a href="https://xavierchen34.github.io/">Xi Chen</a>&nbsp;
      <a href="https://xjqi.github.io/">Xiaojuan Qi</a>&nbsp;
      <a href="https://yukangchen.com/">Yukang Chen</a>&nbsp;
      <a href="https://research.adobe.com/person/zhe-lin/">Zhe Lin</a>&nbsp;
      <a href="https://cseweb.ucsd.edu/~mkchandraker/">Manmohan Chandraker</a>
    <br>
      UCSD&nbsp;
      Adobe
</p>

<p align="center">
  <a href="https://haodong2000.github.io/media/L1FT.mp4">
    <img src="https://haodong2000.github.io/L1FT/media/teaser-poster.jpg" alt="Watch the L1FT demo video" width="100%">
  </a>
  <br>
  <a href="https://haodong2000.github.io/media/L1FT.mp4">▶ Watch the demo video</a>
</p>

## Setup

> Requires Linux, Python 3.10+, a CUDA GPU and EGL.

Run all commands from `L1FT/`. Use a new output directory for each run.

1. Clone the repository

   ```bash
   git clone https://github.com/adobe-research/FarLift.git
   cd FarLift/L1FT
   ```

2. Install L1FT

   ```bash
   python -m pip install -e ".[video,train]"
   ```

3. Set up simulators

   Follow [FastWAM's setup instructions](https://github.com/yuantianyuan01/FastWAM#inference-with-released-checkpoints) in the same Python environment. Keep [L1FT's dependency versions](pyproject.toml) and evaluation settings. Install the complete simulator assets and RoboTwin `task_config/`.

   ```bash
   # LIBERO dependencies
   python -m pip install -e ".[libero]"

   export LIBERO_ROOT=/path/to/LIBERO
   export ROBOTWIN_ROOT=/path/to/FastWAM/third_party/RoboTwin
   ```

4. Download all six checkpoints

   Each model's `model.pt` and `fixed_noise.pt` are saved together, e.g. in `ckpts/LIBERO/FastWAM/`.

   ```bash
   python -m l1ft.download_checkpoints
   ```

## Inference

Run a full case, saving `video.mp4` and `result.json`.

1. LIBERO

   ```bash
   python -m l1ft.infer --model fastwam --benchmark libero \
     --sim-root "$LIBERO_ROOT" --task 0 --episode 0 --output outputs/libero_demo
   ```

2. RoboTwin 2.0

   ```bash
   python -m l1ft.infer --model imagewam --benchmark robotwin \
     --sim-root "$ROBOTWIN_ROOT" --task 0 --episode 0 --domain clean --output outputs/robotwin_demo
   ```

- `--model`: `fastwam`, `imagewam` or `fasterwam`.
- `--task`: task name or index (LIBERO: 0–39; RoboTwin: 0–49).
- `--domain random`: RoboTwin random domain.

## Evaluation

1. LIBERO: one checkpoint

   ```bash
   python -m l1ft.evaluate --model fastwam --benchmark libero \
     --sim-root "$LIBERO_ROOT" --output results/fastwam_libero
   ```

2. RoboTwin 2.0: one checkpoint

   ```bash
   python -m l1ft.evaluate --model imagewam --benchmark robotwin \
     --sim-root "$ROBOTWIN_ROOT" --output results/imagewam_robotwin
   ```

3. LIBERO: all three checkpoints

   ```bash
   bash scripts/evaluate_libero.sh "$LIBERO_ROOT" results/libero
   ```

4. RoboTwin 2.0: all three checkpoints

   ```bash
   bash scripts/evaluate_robotwin.sh "$ROBOTWIN_ROOT" results/robotwin
   ```

- Episodes per checkpoint: LIBERO 2,000; RoboTwin 2.0 10,000.
- Quick test: add `--limit 2`.
- Results: `episodes.jsonl` and `summary.json`.

## Training

Fine-tune a pretrained WAM with endpoint L1 and its original image/video loss.

`--init` accepts the original full `.pt` checkpoint matching `--model` and `--benchmark`:

| Model | LIBERO pretrained weights | RoboTwin pretrained weights |
| --- | --- | --- |
| `fastwam` | [libero_uncond_2cam224.pt](https://huggingface.co/yuanty/fastwam/blob/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705/libero_uncond_2cam224.pt) | [robotwin_uncond_3cam_384.pt](https://huggingface.co/yuanty/fastwam/blob/8eaceeb24c3cc92ff2a9c9a9d266a4941b836705/robotwin_uncond_3cam_384.pt) |
| `imagewam` | [FLUX.2-4B-LIBERO/model.pt](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-LIBERO/blob/5d1b7651b6a0e863fe0556ddc409213c38f6ee85/model.pt) | [FLUX.2-4B-RoboTwin/model.pt](https://huggingface.co/yuyangalin/ImageWAM-FLUX.2-4B-RoboTwin/blob/ca99fe8a80bb4d7252b733996772347ba361d4f1/model.pt) |
| `fasterwam` | [libero/step_021700.pt](https://huggingface.co/hustvl/FasterWAM/blob/6bf9471ced6919a15ab8fded89f7772f5060c44b/libero/step_021700.pt) | [robotwin/step_029355.pt](https://huggingface.co/hustvl/FasterWAM/blob/6bf9471ced6919a15ab8fded89f7772f5060c44b/robotwin/step_029355.pt) |

No checkpoint conversion or `fixed_noise.pt` is needed for these original weights.
L1FT initializes fixed noise reproducibly from `--seed` (default: `42`) and saves it
with every exported checkpoint. An existing L1FT `model.pt` is also accepted with
its adjacent `fixed_noise.pt`; its saved noise is retained. Optimizer state is reset.
Use the complete benchmark policy checkpoint containing `mot` and
`proprio_encoder`, not a video-only backbone or a trainable-only adapter.

Original ImageWAM checkpoints omit the frozen VAE and text encoder. L1FT loads
Qwen3-4B and the original [FLUX.2 autoencoder](https://huggingface.co/black-forest-labs/FLUX.2-dev)
automatically. The latter requires Hugging Face access approval and `hf auth login`.
To reuse a downloaded autoencoder, place it at `assets/flux2/ae.safetensors`
(or `assets/flux2/FLUX.2-dev/ae.safetensors`); `--assets` changes the asset root.

1. Download and extract LIBERO

   ```bash
   huggingface-cli download yuanty/LIBERO-fastwam --repo-type dataset \
     --include '*.tar.gz' --local-dir data/libero
   for archive in data/libero/*.tar.gz; do
     tar -xzf "$archive" -C data/libero
   done
   ```

2. Download and extract RoboTwin 2.0

   ```bash
   huggingface-cli download yuanty/robotwin2.0-fastwam --repo-type dataset \
     --local-dir data/robotwin
   cat data/robotwin/robotwin2.0.tar.gz.part-* | tar -xzf - -C data/robotwin
   ```

   For ImageWAM on RoboTwin only, also prepare non-idle ranges:

   ```bash
   python -m l1ft.prepare_data data/robotwin/robotwin2.0 \
     --output data/robotwin/robotwin2.0/nonidle_ranges.json
   ```

3. Train LIBERO (1×8 GPUs)

   ```bash
   accelerate launch --config_file configs/accelerate.yaml -m l1ft.train \
     --model fastwam --benchmark libero --init /path/to/pretrained/model.pt \
     --data data/libero --sim-root "$LIBERO_ROOT" --output runs/fastwam_libero
   ```

4. Train RoboTwin 2.0 (8×8 GPUs)

   Run on each node with `MACHINE_RANK=0–7` and `MASTER_ADDR` set to node 0's IP. Use shared checkpoint, data and output paths.

   ```bash
   accelerate launch --config_file configs/accelerate.yaml \
     --num_machines 8 --num_processes 64 --machine_rank "$MACHINE_RANK" \
     --main_process_ip "$MASTER_ADDR" --main_process_port 29500 -m l1ft.train \
     --model imagewam --benchmark robotwin --init /path/to/pretrained/model.pt \
     --data data/robotwin --sim-root "$ROBOTWIN_ROOT" --output runs/imagewam_robotwin
   ```

- Defaults: 1.0 epoch, AdamW, LR `1e-5`, BF16. Global batch: LIBERO 128; RoboTwin 1,024.
- Outputs: `checkpoints/`, `evaluations/` and final `model.pt` + `fixed_noise.pt` under `--output`.

## BibTeX

```bibtex

```

## Acknowledgement

- [FastWAM](https://github.com/yuantianyuan01/FastWAM)
- [ImageWAM](https://github.com/yuyangalin/ImageWAM)
- [FasterWAM](https://github.com/hustvl/FasterWAM)
