# CroCo-StableBridge: Risk-Aware Input Routing for a Frozen Stereo Matcher

Code for our **NeurIPS 2026 RoCo-Spring Workshop** paper.<br>
Shao-Kai Liu, Yun-Tze Tsai and Chih-Chung Hsu

[**Paper PDF**](https://cactus8603.github.io/stablebridge-stereo/paper.pdf) · [**Project page**](https://cactus8603.github.io/stablebridge-stereo/)

![StableBridge keeps a clean crop unchanged and selects denoising for its noisy counterpart](docs/figures/example.png)

Example from scene 0022, outside the selector's development scenes: denoising
helps the noisy crop and harms its clean counterpart. Error maps share a color
scale within each row.

## Method

![StableBridge treatment proposal, benefit and harm check, and five-crop voting](docs/figures/overview.png)

Early CroCo features propose a treatment; a benefit and harm check accepts it or
keeps the input unchanged. A treatment is applied to the full stereo pair when
at least three of five crops agree.

## Installation

Linux x86_64, Python 3.12.14 and PyTorch 2.6.0+cu124.
Dependencies are pinned in `pyproject.toml` and `requirements.lock`.
OpenCV needs `libGL.so.1` and `libglib-2.0.so.0`.
The commands below also use `git`, `curl` and `unzip`.

Clone the repository and install the environment:

```bash
git clone https://github.com/cactus8603/stablebridge-stereo.git
cd stablebridge-stereo
bash setup.sh
source .venv/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
```

The installer uses `python3.12`; set `PYTHON_BIN` to use another Python 3.12.14
executable. PyTorch includes the CUDA 12.4 runtime and needs a compatible NVIDIA
driver. Run the commands below from this directory.

## Pretrained weights

Download [weights.zip](https://drive.google.com/file/d/1XDp8a5N77kJrabzSdFfXm33w1WJyCLFK/view)
from Google Drive and extract it from the project directory:

```bash
unzip /path/to/weights.zip
```

This installs the CroCo checkpoint, fixed evidence module and six selector
heads under `weights/`.

## Data

`data/training_features.npz` contains features and targets for 8,784 examples
from 144 pairs in 36 Spring scenes. `data/heldout_predictions.npz` contains
six-fold scene-held-out outputs for calibration and evaluation. Both can be used
without raw images. Samples and folds are in `configs/samples.jsonl`; all training,
pretraining, fine-tuning and validation data are listed in [DATASETS.md](DATASETS.md).

For submission inference, download the Spring and RobustSpring test images:

```bash
python download.py --root /data/stereo --dataset spring-test --workers 1
python download.py --root /data/stereo --dataset robustspring --workers 1
export SPRING_TEST=/data/stereo/datasets/spring/extracted/spring/test
export ROBUST_TEST=/data/stereo/datasets/robustspring/extracted/robust_spring
```

`SPRING_TEST` contains `<scene>/frame_left/` and `<scene>/frame_right/`.
`ROBUST_TEST` contains `<corruption>/test/<scene>/frame_<camera>/`.
Archive URLs and sizes are in `configs/datasets.json`. Downloaded ZIPs are deleted
after extraction; use a dedicated download directory.

## Inference

Run one clean pair:

```bash
python predict.py --mode clean --limit-pairs 1 --output-root runs/preview \
  --clean-test-root "$SPRING_TEST" --robust-test-root "$ROBUST_TEST"
```

Inputs are 1080 × 1920 RGB stereo pairs. Both reference views are predicted as
float32 `.dsp5` files with HDF5 `/disparity` shape `(1080,1920,1)`.
CroCo runs in FP32 with 352 × 704 tiles and overlap 0.9; selector encoding uses
BF16. Selector settings are in `weights/model.json`.

The default batch size is four pairs; use `--batch-pairs 1` to reduce memory.
Clean pairs must select the identity treatment or inference stops.

## Evaluation

Evaluate the supplied scene-held-out crop predictions on CPU:

```bash
python evaluate.py --output runs/evaluation.json
python -m pytest -q tests
```

| Input | CroCo Abs (px) | StableBridge Abs (px) |
| --- | ---: | ---: |
| Clean | 0.684384 | 0.684384 |
| Corrupted | 2.724254 | 2.585896 |

The corrupted error reduction is 5.079%, with a 95% scene-resampling interval of
3.600%–6.567%. These are six-fold results with fitted models, thresholds and
decisions held fixed during scene resampling. To evaluate a new cross-validation
run, pass its `heldout_predictions.npz` with `--predictions` and the matching
feature file with `--data`.

## Training

### Selector heads

Reproduce the six outer folds and their inner-fold threshold calibration, then
fit the six deployment heads on all development scenes:

```bash
python train.py --stage cross-validation --output runs/fitting --device cuda
python train.py --stage final --evaluation runs/fitting/heldout_predictions.npz \
  --output runs/model --device cuda
```

For a deployment-head refit using the supplied calibration, skip the first
command and omit `--evaluation` in the second.
The heads use CroCo blocks 1 and 8 with seeds 17, 43 and 89. Training uses
80 epochs, width 128, batch size 512, AdamW at learning rate 0.001 and weight
decay 0.001, cosine decay and gradient clipping at 5. CroCo and the evidence
module stay frozen. The loss is in `stablebridge/optimization.py`.

Both stages also support `--device cpu`. Repeat the same command to resume
training; resource measurements are saved in `resources.json`.

### Features and targets

To rebuild the training data from Spring images and left disparity:

```bash
python download.py --root /data/stereo --dataset spring-train --workers 1
export SPRING_ROOT=/data/stereo/datasets/spring/extracted/spring
python prepare.py --dataset-root "$SPRING_ROOT" --output runs/training_features.npz
```

Preparation requires CUDA and can resume. Add `--data runs/training_features.npz`
to both training commands above, using new output directories and the resulting
cross-validation predictions for final fitting.

## KITTI 2015 and MPI Sintel Stereo

已完成的課程實驗、兩種選擇器訓練配方與保留測試結果見 [繁體中文成果報告](docs/kitti_sintel_results_zh.md)。本次實際環境為 Python 3.12.16、PyTorch 2.9.1+cu128；資料來源、完整性檢查及本機執行產物詳見報告。

簡報使用的 [seed、硬體與計時核對](docs/stereo_audit_zh.md) 附有 [機器可讀數據](docs/stereo-audit.json) 和 [重算程式](tools/audit_stereo_results.py)。

此分支保留 `runs/` 中的課程實驗結果、選擇器與推論檢查紀錄。期末簡報、完整特徵檔及高解析度原圖僅保留於本機。原始資料集、完整 CroCo 權重及逐筆暫存檔需依下方步驟另外準備。

The course project fits an independent selector and threshold for each dataset.
Both use the same frozen Spring-fine-tuned CroCo, the released fixed evidence
module, and the three original input treatments. Training targets and reported
metrics use left-reference disparity on a native-resolution 352 × 704 center crop.

Use the environment and weight archive above. Point the commands to the extracted
labeled [KITTI 2015 Stereo](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)
and [MPI Sintel Stereo](https://sintel.is.tue.mpg.de/stereo) training sets.
KITTI needs `image_2`, `image_3` and `disp_occ_0`. Sintel needs the stereo
archive with both cameras, both rendering passes, disparities, occlusions and
out-of-frame masks. The temporal optical-flow archive lacks required stereo inputs.

```bash
python prepare_stereo.py --dataset kitti2015 --root /data/KITTI2015 \
  --kitti-mapping /data/KITTI2015/devkit/mapping/train_mapping.txt \
  --output runs/kitti/features.npz
python adapt_stereo.py --dataset kitti2015 --data runs/kitti/features.npz \
  --spring-bundle weights/model.json --output runs/kitti/model

python prepare_stereo.py --dataset sintel --root /data/MPI-Sintel-stereo \
  --output runs/sintel/features.npz
python adapt_stereo.py --dataset sintel --data runs/sintel/features.npz \
  --spring-bundle weights/model.json --output runs/sintel/model
```

Preparation uses the unmodified pair and four deterministic photometric
corruptions at severity 2 (Gaussian noise, impulse noise, Gaussian blur, JPEG).
The treated pairs are evaluated by CroCo to obtain the supervision. Sintel uses
four uniformly spaced frames per sequence and rendering pass. Use
`--sintel-frames 0` for all frames, or `--severities 1 2 3` to evaluate all
three severity levels. Repeating the same preparation command resumes completed
pairs. Each configuration needs its own output path.

The split assigns roughly 60/20/20% of groups to head fitting, threshold
calibration, and final testing. KITTI uses the raw drive mapping when provided
or discovered, and excludes entries with unknown drives in that mode. Without
the mapping, the script splits by benchmark pair and records that drives can
overlap. Sintel groups by named sequence and keeps both rendering passes
together. Clean in the metrics means *no added corruption*, including when the
Sintel rendering pass is named `final`.

Each model directory contains the trained heads, `model.json`, the group split
and metrics in `evaluation.json`, and the held-out decisions. The report
compares unchanged CroCo, the Spring selector (when supplied), and the
dataset-specific selector on identical test crops. For KITTI, use pixel-weighted
D1 on nonzero labels. For Sintel, use pixel-weighted absolute disparity error
and >1 px rate on visible, in-frame labels, broken down by rendering pass.
The report also includes clean error, intervention counts and the proportion of
changed crops harmed. All scores here are local crop evaluations. The KITTI
benchmark directs student projects to use a split of its labeled training set.

To export the reserved pairs with relative paths to both images, their disparity
and visibility masks, run the commands below with the same roots and split seed.
The Sintel manifest includes every frame in the held-out sequences. The scored
center-crop experiment uses the frame sample selected during preparation.

```bash
python stereo_holdout.py --dataset kitti2015 --root /data/KITTI2015 \
  --kitti-mapping /data/KITTI2015/devkit/mapping/train_mapping.txt --output runs/kitti/test_pairs.csv
python stereo_holdout.py --dataset sintel --root /data/MPI-Sintel-stereo --output runs/sintel/test_pairs.csv
```

Run the trained model on a rectified RGB image pair with the same pixel dimensions.

```bash
python predict_stereo.py --bundle runs/kitti/model/model.json \
  --left left.png --right right.png --output runs/kitti/example
```

The default output is a left-reference center-crop disparity array in native
pixels with coordinates in `metadata.json`. Use `--mode full` for the separate
full-image voting and tiling protocol.

## Submission

Generate all clean and corrupted predictions, then pack them with the included
official Linux x86_64 tools:

```bash
python predict.py --mode all --output-root runs/predictions \
  --clean-test-root "$SPRING_TEST" --robust-test-root "$ROBUST_TEST"
python package_submission.py --predictions-root runs/predictions \
  --clean-test-root "$SPRING_TEST" --robust-test-root "$ROBUST_TEST" \
  --output-dir runs/submission --mode all --execute
```

Submit `runs/submission/disp1_submission.hdf5` for clean test and
`runs/submission/disp1_robustness.hdf5` for robustness. Robustness packing requires
all 21 conditions, including clean: 21,000 pairs and 42,000 disparity maps.
Omit `--execute` to check coverage and format before packing.

Repeat the prediction command to resume. Use a new output directory if the
model, input data, batch size or software changes. To use refitted heads, add
`--bundle runs/model/model.json` to both commands.

## Compute

Each stage can run on one RTX 3090 (24 GiB). Full-resolution FP32 CroCo inference
used 6.821 GiB peak allocated memory with four pairs per batch. Training times,
measurement conditions and CPU/storage requirements are in [COMPUTE.md](COMPUTE.md).

## Citation

```bibtex
@misc{liu2026crocostablebridge,
  title={CroCo-StableBridge: Risk-Aware Input Routing for a Frozen Stereo Matcher},
  author={Liu, Shao-Kai and Tsai, Yun-Tze and Hsu, Chih-Chung},
  year={2026},
  howpublished={RoCo-Spring Workshop, NeurIPS 2026},
  url={https://github.com/cactus8603/stablebridge-stereo/blob/main/docs/paper.pdf}
}
```

## Acknowledgements

This code uses [CroCo](https://github.com/naver/croco). Its code and weights retain
the upstream terms in [LICENSE](vendor/croco/LICENSE),
[NOTICE](vendor/croco/NOTICE) and
[NOTICE_CHECKPOINTS](vendor/croco/NOTICE_CHECKPOINTS).
Dataset terms are linked in [DATASETS.md](DATASETS.md).
