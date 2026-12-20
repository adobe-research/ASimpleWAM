# You Only Denoise Once: $L_1$ Fine-Tuning for One-Step Action Prediction in World Action Models

[![Page](https://img.shields.io/badge/Project-Page-pink?logo=googlechrome&logoColor=white)](https://haodong2000.github.io/L1FT/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.27170)
[![GitHub](https://img.shields.io/github/stars/adobe-research/ASimpleWAM?style=default&label=GitHub%20★&logo=github)](https://github.com/adobe-research/ASimpleWAM)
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

1. Clone the repository

   ```bash
   git clone https://github.com/adobe-research/ASimpleWAM.git
   cd ASimpleWAM/L1FT
   ```

2. Install L1FT

   ```bash
   python -m pip install -e ".[video,train]"
   ```

3. Set up simulators

   Follow [FastWAM's setup instructions](https://github.com/yuantianyuan01/FastWAM#inference-with-released-checkpoints) in the same Python environment. Keep [L1FT's dependency versions](pyproject.toml) and evaluation settings. Install the complete simulator assets and RoboTwin `task_config/`.

   L1FT and FAR use the same [bottle-task preparation fix](../assets/RoboTwin2.0/compat/README.md). Keep the recorded FastWAM RoboTwin runtime: newer official revisions also change scene generation and are not interchangeable for these fixed evaluation cases.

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
- `--task`: task name or zero-based index (LIBERO: 0–39; RoboTwin: 0–49).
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

Fine-tune a pretrained WAM with endpoint $L_1$ and its original image/video loss.

1. Download and prepare training data

   ```bash
   bash scripts/prepare_data.sh LIBERO
   bash scripts/prepare_data.sh RoboTwin2.0
   ```

- Prepares `data/libero` and `data/robotwin`, including ImageWAM's non-idle ranges.
- ImageWAM requires [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) access approval and `hf auth login`.

2. Train LIBERO (1x8 GPUs)

   ```bash
   bash scripts/train.sh LIBERO fastwam /path/to/pretrained/model.pt
   ```

3. Train RoboTwin 2.0 (8x8 GPUs)

   ```bash
   bash scripts/train.sh RoboTwin2.0 imagewam /path/to/pretrained/model.pt
   ```

- Use a full pretrained policy checkpoint matching the model and benchmark.
- Run RoboTwin on each node with `MACHINE_RANK=0-7` and `MASTER_ADDR` set to node 0's IP; use shared paths.
- Outputs: `runs/{fastwam,imagewam,fasterwam}_{libero,robotwin}/`

## BibTeX

```bibtex
@article{li2026you,
  title={You Only Denoise Once: $L_1$ Fine-Tuning for One-Step Action Prediction in World Action Models},
  author={Li, Haodong and Liu, Shaoteng and Huang, Wei and Wang, Tianyu and Ge, Chongjian and Yang, Shuai and Liu, Chenzhi and Wang, Zanyi and Chen, Xi and Qi, Xiaojuan and others},
  journal={arXiv preprint arXiv:2612.27170},
  year={2026}
}
```

## Acknowledgement

- [FastWAM](https://github.com/yuantianyuan01/FastWAM)
- [ImageWAM](https://github.com/yuyangalin/ImageWAM)
- [FasterWAM](https://github.com/hustvl/FasterWAM)
