# A Simple World Action Model

[![Page](https://img.shields.io/badge/Project-Page-pink?logo=googlechrome&logoColor=white)](https://haodong2000.github.io/FAR/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)]()
[![GitHub](https://img.shields.io/github/stars/adobe-research/FarLift?style=default&label=GitHub%20★&logo=github)](https://github.com/adobe-research/FarLift)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Model-yellow)](https://huggingface.co/haodongli/FAR)

This `FAR/` directory contains the implementation of **A Simple World Action Model** in the shared FarLift repository. See the [repository overview](../README.md) for both FAR and L1FT, and the shared [license](../LICENSE).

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
  <a href="https://haodong2000.github.io/media/FAR.mp4">
    <img src="assets/media/teaser-poster.jpg" alt="Watch the FAR demo video" width="100%">
  </a>
  <br>
  <a href="https://haodong2000.github.io/media/FAR.mp4">▶ Watch the demo video</a>
</p>

## Setup

> Simulator requirements: Linux, Python 3.10, NVIDIA GPU with EGL.

Run all installation, inference, evaluation, and training commands below from the `FAR/` project directory. Relative paths such as `assets/`, `ckpts/`, `data/`, `outputs/`, and `results/` refer to locations inside `FAR/`.

1. Clone the shared repository and enter FAR

   ```bash
   git clone https://github.com/adobe-research/FAR.git FarLift
   cd FarLift/FAR
   ```

2. Install FAR

   ```bash
   python -m pip install -e ".[video,train]"
   ```

3. Set up simulators

- Install simulators and assets following [FastWAM](https://github.com/yuantianyuan01/FastWAM#inference-with-released-checkpoints), in FAR's Python environment. Retain [FAR's dependency versions](pyproject.toml) and inference/evaluation configs.
- Set simulator paths, then run the remaining commands from the `FAR/` project directory.

   ```bash
   export LIBERO_ROOT=/path/to/LIBERO
   export ROBOTWIN_ROOT=/path/to/FastWAM/third_party/RoboTwin
   ```

4. Download all checkpoints (~59 GB)

   > [DINOv3-H](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) and [DINOv3-7B](https://huggingface.co/facebook/dinov3-vit7b16-pretrain-lvd1689m) require access approval.

   ```bash
   hf auth login
   python scripts/download_assets.py
   ```

## Inference

Run a full case, save `video.mp4` and `result.json`.

1. LIBERO

   ```bash
   MUJOCO_GL=egl python infer.py --benchmark LIBERO --backbone I-JEPA-H \
     --simulator "$LIBERO_ROOT" --task 0 --episode 0 --output outputs/libero_demo
   ```

2. RoboTwin 2.0

   ```bash
   python infer.py --benchmark RoboTwin2.0 --backbone DINOv3-H \
     --simulator "$ROBOTWIN_ROOT" --task 0 --episode 0 --domain clean --output outputs/robotwin_demo
   ```

- `--task`: ID or name in `assets/{LIBERO,RoboTwin2.0}/tasks.json`.
- `--domain random`: RoboTwin random domain.
- Use a new output directory for each run.

<details>
<summary>Predict actions from images</summary>

Saves denormalized `H × D` actions.

```bash
python infer.py --benchmark LIBERO --backbone I-JEPA-H \
  --images assets/examples/libero/third_person.png assets/examples/libero/wrist.png \
  --task 0 --output actions.npy
```

RoboTwin 2.0: head, left wrist, right wrist.

```bash
python infer.py --benchmark RoboTwin2.0 --backbone DINOv3-H \
  --images assets/examples/robotwin/head.png \
           assets/examples/robotwin/left_wrist.png \
           assets/examples/robotwin/right_wrist.png \
  --task 0 --output actions.npy
```
</details>

## Evaluation

1. LIBERO: one checkpoint

   ```bash
   MUJOCO_GL=egl python eval.py --benchmark LIBERO --backbone I-JEPA-H \
     --simulator "$LIBERO_ROOT" --output results/libero_ijepa
   ```

2. RoboTwin 2.0: one checkpoint

   ```bash
   python eval.py --benchmark RoboTwin2.0 --backbone DINOv3-H \
     --simulator "$ROBOTWIN_ROOT" --output results/robotwin2.0_dino
   ```

3. LIBERO: all seven checkpoints

   ```bash
   bash scripts/eval_all.sh LIBERO "$LIBERO_ROOT" results/libero_all
   ```

4. RoboTwin 2.0: all seven checkpoints

   ```bash
   bash scripts/eval_all.sh RoboTwin2.0 "$ROBOTWIN_ROOT" results/robotwin2.0_all
   ```

- Episodes per checkpoint: LIBERO 2,000; RoboTwin 2.0 10,000.
- Quick test: add `--limit 2` to `eval.py`.
- Use a new output directory when changing weights, cases or the simulator.

## Training

Train the action model from frozen visual features and only an $L_1$ loss.

1. Download and prepare training data

   ```bash
   python scripts/prepare_data.py --benchmark LIBERO
   python scripts/prepare_data.py --benchmark RoboTwin2.0
   ```

- Downloads native data under `data/raw/` and prepares in `data/libero` and `data/robotwin`.
- Download sizes: LIBERO ~34 GB, RoboTwin 2.0 ~415 GB (clean + randomized).

2. Train LIBERO (1x8 GPUs)

   ```bash
   bash scripts/train.sh LIBERO
   ```

3. Train RoboTwin 2.0 (8x8 GPUs)

   Run on each node with `NODE_RANK=0-7` and `MASTER_ADDR` set to node 0's IP.

   ```bash
   bash scripts/train.sh RoboTwin2.0
   ```

## BibTeX

```bibtex

```
