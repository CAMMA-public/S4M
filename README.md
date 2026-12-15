# **S4M: 4-points to Segment Anything**
### *Prompting SAM like a Sonographer*

_Adrien Meyer, Lorenzo Arboit, Giuseppe Massimiani, Shih-Min Yin, Didier Mutter, Nicolas Padoy_

[![arXiv](https://img.shields.io/badge/arxiv-2503.05534-red)](https://arxiv.org/abs/2503.05534) [![IJCARS](https://img.shields.io/badge/IJCARS-paper-blue)](https://link.springer.com/article/10.1007/s11548-026-03689-x)

This article will be presented at IPCAI 2026, Nagoya, Japan
> 🚨 **NEW:** We added an interative demo and a checkpoint pretrained on a large scale ultrasound dataset!

<table align="center">
  <tr>
    <td valign="middle" align="center" width="60%">
      <img src="assets/majorMinorPoint.png" alt="majorMinor" width="100%">
    </td>
    <td valign="middle" align="center" width="34%">
      <img src="assets/S4M_MMOTU_prompt_demo_labeled.gif" alt="S4M demo gif" width="100%">
    </td>
  </tr>
</table>

S4M prompts SAM using only four points: the endpoints of the major and minor axes, inspired by sonographic measurements. We refer to these as the **major/minor points**.
A **Canvas** auxiliary task helps the model learn the relationships between these points and encode shape.
S4M is designed for medical image segmentation, with examples on ultrasound and endoscopic surgery data.

## Install
<details>
<summary>Click to expand Install</summary>

This guide installs S4M in a [uv](https://docs.astral.sh/uv/) environment (Python 3.12, torch 2.9.1 + CUDA 13.0, tested with gcc-13).

Clone the repo
```bash
git clone https://github.com/CAMMA-public/S4M
cd S4M
```

Create the environment and install the dependencies pinned in `pyproject.toml` (includes the `ruff` dev tool).
```bash
uv sync
source .venv/bin/activate
```

`mmcv` has no prebuilt wheel for this torch version, so it is compiled from source. Install `ninja` first: without it PyTorch compiles the CUDA ops one file at a time, which is much slower. The build needs the CUDA toolkit (`nvcc`); adjust `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST` (your GPU's compute capability, e.g. `8.6`; compiling only for your GPU saves a lot of time) and `MAX_JOBS` (parallel compile jobs, each can use a few GB of RAM) to your machine.
```bash
uv pip install ninja

export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=16

MMCV_WITH_OPS=1 FORCE_CUDA=1 uv pip install "mmcv==2.1.0" --no-build-isolation --no-cache
```

> Python 3.13+ is not supported: `mmcv==2.1.0` fails to build there.
> Since `mmcv` is installed outside `pyproject.toml`, re-sync with `uv sync --inexact` so it is not removed.

Download the pretrained checkpoints, endoscapes (endoscopic surgery) and mmotu (ultrasound)

UltraS4M is pretrained on the US-43d dataset from ![UltraSam](https://github.com/CAMMA-public/UltraSam).
```bash
wget -O ./UltraS4M_majmin.pth "https://s3.unistra.fr/camma_public/github/S4M/UltraS4M_majmin.pth"
```
</details>

## Interactive demo
<details>
<summary>Click to expand Interactive demo</summary>

The interactive demo lets you segment one image from user-provided prompts in a GUI, without a ground-truth annotation file.

```bash
export PYTHONPATH=$PYTHONPATH:.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

python demo_s4m_interactive.py
```

The first four clicks define two pairs of major/minor points. The demo draws the two lines, assigns the longer pair as the major axis and the shorter pair as the minor axis, then runs S4M. After the first mask, select a correction type with the Positive/Negative checkboxes, click correction points, and use `Segment / Update` to run S4M again.

All CLI options are optional:

```bash
python demo_s4m_interactive.py \
  --image sample_dataset/sample_images/test.MMOTU_2d__00003.png \
  --config S4M/configs/S4M/mmotu_majmin.py \
  --checkpoint UltraS4M_majmin.pth \
  --device cpu
```

Use a custom image:

```bash
python demo_s4m_interactive.py \
  --image /path/to/image.png
```

Use another config/checkpoint pair, for example Endoscapes:

```bash
python demo_s4m_interactive.py \
  --image /path/to/image.png \
  --config S4M/configs/S4M/endoscapes_majmin.py \
  --checkpoint endoscapes_majmin.pth
```

Run on GPU when CUDA is available:

```bash
python demo_s4m_interactive.py \
  --device cuda:0
```

Options:
- `--image`: image path to open in the demo.
- `--config`: S4M config used to build the model and image transforms.
- `--checkpoint`: model checkpoint to load.
- `--device`: inference device, for example `cpu` or `cuda:0`.

</details>

## Testing the model (ultrasound)
<details>
<summary>Click to expand Testing</summary>

To test on sample MMOTU datasets, using ```model.num_mask_refinements=0``` extra points (ie only the 4 major/minor points)
```bash
export PYTHONPATH=$PYTHONPATH:.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
mim test mmdet S4M/configs/S4M/mmotu_majmin.py --checkpoint mmotu_majmin.pth --cfg-options model.num_mask_refinements=0 --work-dir ./work_dir/example --show-dir ./show_dir
```

in the work_dir, you will find a "show_dir" with the predictions.

![mmotu_no_refinement](assets/mmotu_no_refinement.png)

To test on sample MMOTU datasets, using ```model.num_mask_refinements=3```, meaning 3 extra points are added to the 4 major/minor points as successive positive (green) or negative (red) correction points.
```bash
mim test mmdet S4M/configs/S4M/mmotu_majmin.py --checkpoint mmotu_majmin.pth --cfg-options model.num_mask_refinements=3 --work-dir ./work_dir/example --show-dir ./show_dir
```

![mmotu_no_refinement](assets/mmotu_with_refinement.png)

</details>

## Custom training
<details>
<summary>Click to expand Custom training</summary>

Let's download a small custom dataset in ```./data```, "balloons"

```bash
python S4M/tools/dl_balloons.py
```


Let's finetune S4M. We modify the training config inline. You can also create a custom config file instead.
```bash
export PYTHONPATH=$PYTHONPATH:.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

mim train mmdet S4M/configs/S4M/endoscapes_majmin.py \
  --work-dir ./work_dir/balloon_train \
  --cfg-options \
    load_from=endoscapes_majmin.pth \
    resume=False \
    train_dataloader.batch_size=2 \
    train_dataloader.dataset.data_root=data/balloon \
    train_dataloader.dataset.ann_file=train/annotation_coco_rle.json \
    train_dataloader.dataset.data_prefix.img=train \
    train_dataloader.dataset.metainfo.classes="('background','balloon')" \
    val_dataloader.dataset.data_root=data/balloon \
    val_dataloader.dataset.ann_file=val/annotation_coco_rle.json \
    val_dataloader.dataset.data_prefix.img=val \
    val_dataloader.dataset.metainfo.classes="('background','balloon')" \
    test_dataloader.dataset.data_root=data/balloon \
    test_dataloader.dataset.ann_file=val/annotation_coco_rle.json \
    test_dataloader.dataset.data_prefix.img=val \
    test_dataloader.dataset.metainfo.classes="('background','balloon')" \
    val_evaluator.0.ann_file=data/balloon/val/annotation_coco_rle.json \
    val_evaluator.1.ann_file=data/balloon/val/annotation_coco_rle.json \
    test_evaluator.0.ann_file=data/balloon/val/annotation_coco_rle.json \
    test_evaluator.1.ann_file=data/balloon/val/annotation_coco_rle.json \
    optim_wrapper.optimizer.lr=1e-5 \
    train_cfg.max_iters=200 \
    train_cfg.val_interval=100 \
    param_scheduler.0.end=100 \
    param_scheduler.1.end=200 \
    param_scheduler.1.milestones="[100,150]"
```

Let's test the model!
```bash
CKPT=$(cat work_dir/balloon_train/last_checkpoint)

mim test mmdet S4M/configs/S4M/endoscapes_majmin.py \
  --checkpoint "$CKPT" \
  --cfg-options \
    test_dataloader.dataset.data_root=data/balloon \
    test_dataloader.dataset.ann_file=val/annotation_coco_rle.json \
    test_dataloader.dataset.data_prefix.img=val \
    test_dataloader.dataset.metainfo.classes="('background','balloon')" \
    test_evaluator.0.ann_file=data/balloon/val/annotation_coco_rle.json \
    test_evaluator.1.ann_file=data/balloon/val/annotation_coco_rle.json \
    model.num_mask_refinements=0 \
  --work-dir ./work_dir/balloon_test \
  --show-dir ./show_dir
```

![ballons](assets/balloons.jpg)

</details>

## Citation

If you find our work helpful for your research, please consider starring the repository ⭐ and citing our paper using the following BibTeX entry:

```bibtex
@article{meyer2026s4m,
  title={S4M: 4-points to segment anything},
  author={Meyer, Adrien and Arboit, Lorenzo and Massimiani, Giuseppe and Yin, Shih-Min and Mutter, Didier and Padoy, Nicolas},
  journal={International Journal of Computer Assisted Radiology and Surgery},
  pages={1--9},
  year={2026},
  publisher={Springer}
}

```

---


