# Quick start

## Selected draft-TTA packages

The package banner identifies the supplied weights and their training data.
The main package is TVS seed 1, trained on Train + Val-sel and fixed to epoch 2.
The control package is CD seed 0, trained on Train only, selected epoch 1.
Both use the frozen A1-i seed 0 conv_up head and the unchanged shared refiner.
Training D4 augmentation and draft corruption are not applied at inference.
Neither refiner has a detail head or a delta bound.

The safetensors metadata controls draft_tta: d4 enables eight D4 encoder/head
views; none (also the default for older metadata) preserves the original path.
Directions are four rotations followed by an optional width flip. Original-view
logits are reused, views 1..7 are inversely aligned and sequentially accumulated
in float32, then divided by 8. The average is over logits, not probabilities.
Only the original-view feature map is passed to the refiner. The model never
receives K or a final-step signal; one core call produces each refinement step.

For d4 packages, phase1 caches both the original float32 feature map (16MiB)
and float32 TTA draft logits (4MiB). Actual storage is 20 MiB/image plus two NPY
headers, about 16.31 GiB for 835 images. Phase2 loads these tensors after releasing
the encoder. The legacy none path still caches only 16 MiB/image. Single-pass
supports the same TTA and keeps encoder/refiner together without a disk cache.

Planning estimates on single 48 GB L40S GPU: eight encoder forwards at 0.04 s each
cost 0.32 s/image, and refinement costs approximately 0.012 s/step/image. For 835
images at K4, this gives 267.2 s encoding and 40.1 s refinement before model load,
output and cache I/O; allow roughly 6-10 minutes per invocation. Running separate
K1/K2/K4 outputs repeats encoding, so allow approximately 15-30 minutes total.
These are estimates; the older resource tables below are historical none-mode
measurements. A full clean/stress engineering acceptance reserves two hours
and 64 GiB scratch, including prefix traces and fresh repository comparisons.

Use the encoder acquisition options and the out_k1/out_k2/out_k4 commands below.
The small package contains no encoder weights. The distributed Quick start
supplies the SCC source directory and encoder download URL. The repository
template and the maintainer packaging examples retain deployment placeholders.
No installation or download is performed by inference itself.

Direct encoder ZIP download:
<ENCODER_ZIP_URL>


Unzip the small Gradescope package into an empty folder, prepare Python 3.12,
acquire the encoder using exactly one of the three options below, then run
inference. Dependencies and remote encoder sources need network access during
preparation; inference itself is completely offline.

```bash
unzip gradescope.zip -d midway
cd midway
mkdir -p .cache/pip .cache/hf .cache/torch .cache/xdg
export PIP_CACHE_DIR="$PWD/.cache/pip" HF_HOME="$PWD/.cache/hf"
export TORCH_HOME="$PWD/.cache/torch" XDG_CACHE_HOME="$PWD/.cache/xdg"
export TMPDIR="${TMPDIR:-/tmp}"  # must be outside this extracted folder
```

Choose one environment option:

**On BU SCC (simplest):** a teammate tested the following course environment
successfully. No venv or package installation is needed for this option.

```bash
module load miniconda/25.3.1
module load academic-ml/fall-2026
conda activate fall-2026-pyt
```

**Other machines:** create a Python 3.12 virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Acquire the encoder using **one** option (replace the placeholders):

**(1) On BU SCC:** copy from the supplied local directory. The directory and
encoder files must be readable by the `ec523kbta` group; parent directories
must be searchable by that group.

```bash
python submission/fetch_encoder.py --from-dir "<SCC_ENCODER_DIR>" --dest submission/encoder
```

**(2) On other machines:** download the separate encoder ZIP.

```bash
python submission/fetch_encoder.py --from-url "<ENCODER_ZIP_URL>" --dest submission/encoder
```

**(3) Fallback:** use an approved Hugging Face account with access to the model.

```bash
# Authenticate in this HF_HOME first if not already logged in.
hf auth login
HF_HUB_OFFLINE=0 python submission/fetch_encoder.py --from-hf --dest submission/encoder
```

The Hugging Face option requires your own approved account and login. It uses
model facebook/dinov3-vitl16-pretrain-lvd1689m at revision
`ea8dc2863c51be0a264bab82070e3e8836b02d51`. Option (1) and local `file://` ZIP
URLs work offline. A remote URL must return ZIP bytes, not a sharing/HTML page.
Every source is checked against the three SHA-256 hashes embedded in the
script and listed in submission/encoder_sha256.json. Already verified files
are reused; failed preparation removes staged downloads/copies.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for k in 1 2 4; do
  python submission/predict.py --checkpoint submission/model.safetensors \
    --baseline submission/baseline.safetensors --encoder-dir submission/encoder \
    --input /path/to/images --output "out_k${k}" --steps "$k" --device cuda
done
```

**out_kK/road_masks/ contains the final masks after exactly K refinement rounds (K = 1, 2, 4). Each folder's run.json also records "steps": K.**

Replace /path/to/images with your own input folder. For a single run, use the
command inside the loop with --steps 4 --output out_k4 (or another desired K).
Each output directory must be new or empty.

**The TA-required result folder is `<output>/road_masks/`: one PNG per image,
uint8, 1 = road and 0 = non-road, with exactly the input H x W dimensions.**
For CPU, prepare CPU wheels and use `--device cpu`. The default two-phase path
needs about 16 MiB of temporary disk per image, outside the package/output.
No labels are needed. No resizing is performed; non-1024 x 1024 inputs fail.

## Measured resources

Measured on an NVIDIA A40 with 835 images of 1024 x 1024 pixels in default
two-phase mode, without traces (GPU check job 8386872). Times include phase
model loading and file I/O; memory is peak PyTorch-allocated CUDA memory.
GB and MB below are decimal (10^9 and 10^6 bytes); MiB and GiB are binary
(2^20 and 2^30 bytes).

| Steps K (ablation none) | Encoding (s) | Refinement (s) | Refinement peak (GB) |
|---|---:|---:|---:|
| 1 | 124.190 | 37.333 | 0.579 |
| 2 | 119.877 | 45.188 | 0.584 |
| 4 | 123.484 | 66.070 | 0.584 |
| 8 | 120.692 | 106.333 | 0.584 |

Encoding peak memory was 1.400 GB (1,400,381,952 bytes) in all four runs.
Releasing the encoder reduced allocated memory from 1.247 GB
(1,247,177,216 bytes) to 33.609 MB (33,608,704 bytes). Cached float32 features
occupy 16 MiB per image plus a 128-byte NPY header: 14,009,082,240 bytes
(13.047 GiB) for 835 images, verified in the job's retained run.json files.

## EC523 midway submission: frozen DINOv3 and looped road refiner

This package performs image-only, offline inference. It never opens annotation
files. Submit one checkpoint for every loop count; do not ensemble the seeds.
The default Midway model is v2 seed 0, best epoch 7, trained with four supervised
updates. Input images must be RGB-compatible 1024 x 1024 tiles. They are not
resized, cropped or augmented.

## Environment

Use Python 3.12 (development used 3.12.4). Prepare the environment before
disconnecting the machine from the network. For CUDA 12.4:

```bash
mkdir -p .cache/pip .cache/tmp .cache/xdg .cache/torch .cache/hf
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="${TMPDIR:-/tmp}"
export XDG_CACHE_HOME="$PWD/.cache/xdg" TORCH_HOME="$PWD/.cache/torch"
export HF_HOME="$PWD/.cache/hf"
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For CPU, install the CPU-compatible torch/torchvision wheels of the same
versions instead. The fixed requirements include transformers 4.57.6, which
provides DINOv3 support. No package or weight downloads occur at inference.
Run commands from the package root; no SCC modules, personal paths or tokens
are needed. The scripts locate `src/` relative to their own files.

## Required files

Distribute the following layout, preserving the Python source tree. Do not
include the virtual environment, caches, datasets, training checkpoints or
course-owned starter files.

```text
requirements.txt
src/looproad/                 # project Python sources; exclude __pycache__
submission/
  __init__.py
  model.py
  baseline.py
  predict.py
  fetch_encoder.py
  encoder_sha256.json         # pinned model identity, revision and three hashes
  README.md
  model.safetensors          # exported refiner parameters and model buffers
  baseline.safetensors       # frozen head parameters, BN buffers and head metadata
  encoder/
    LICENSE.md               # included in the small package
    config.json              # acquired by fetch_encoder.py
    preprocessor_config.json # acquired by fetch_encoder.py
    model.safetensors        # acquired frozen DINOv3 web encoder
```

The encoder files must be actual readable files, not dangling symlinks into a
developer's HF cache. The input argument `--encoder-dir` is an explicit local
directory: it is never interpreted as a Hugging Face repository ID. Loading
uses `local_files_only=True`. Normalization mean/std are read from the supplied
preprocessor configuration; the image processor is never applied to images.
The encoder is DINOv3 ViT-L/16, model ID
`facebook/dinov3-vitl16-pretrain-lvd1689m`, subject to the DINOv3 License.
The upstream LICENSE.md is included in both the small package and separate
encoder ZIP. The three encoder files are obtained in a preparation step,
not during inference. The small package omits all three encoder files.

Before loading any encoder, predict.py verifies the pinned SHA-256 hashes.
It caches successful verification in encoder/.encoder_verified.json using
file size, nanosecond mtime and ctime. Unchanged files avoid repeated hashing
of the 1.2 GB weights. Modified files are rehashed; missing or mismatched files
produce an error directing the user to fetch_encoder.py. A read-only encoder
directory works without the cache, with a full rehash on each run. The cache
is only a local speed optimization and is not included in either ZIP.

The author prepares the two small files using trusted local training artifacts:

```bash
python scripts/export_submission.py
```

This exports `runs/exp/e0_v2_s0/best.pt` and
`runs/linear_probe/checkpoints/dinov3_vitl16_web_bn_posw4.pt`, with architecture
metadata, to `submission/`. Optimizer, scheduler, histories and RNG states are
excluded. Deterministic position encoding and BN buffers remain because strict
model loading requires them. Exports are ignored by git and are distributed
separately. The preparation tool refuses to overwrite existing exports.

## Two-phase execution and inference commands

By default, phase 1 loads the encoder and probe, then encodes all images and
saves the original float32 [1,1024,64,64] features as temporary NPY files. It
does not quantize or downcast them. After encoding finishes, the encoder is
deleted, Python garbage collection runs, and the CUDA allocator cache is
emptied. Only the probe remains when refiner weights are loaded. Phase 2 reads
one cached tensor at a time, recomputes y0 with the frozen probe and runs the
externally controlled loop. This prevents encoder/refiner GPU co-residency.

Temporary storage is approximately 16 MiB/image plus NPY headers and margin
(about 13.1 GiB for 835 images). Free disk space is checked before model loading.
The default cache parent is `$TMPDIR`, or the system temporary directory when
unset. It must be outside this source/package tree and the output directory.
`--cache-dir /path/to/scratch` chooses a parent for a unique cache subdirectory;
only that subdirectory is removed. A try/finally removes it on success or
failure. `--keep-cache` retains it for debugging and prints its location.
`--single-pass` restores image-at-a-time inference with encoder and refiner
co-resident and needs no feature cache. Its predictions are identical.

Set the offline environment for every invocation:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

Directory input, preserving subdirectories in prediction IDs:

```bash
python submission/predict.py --checkpoint submission/model.safetensors \
  --baseline submission/baseline.safetensors --encoder-dir submission/encoder \
  --input images --output predictions/k4 --steps 4 --device cuda --save-trace
```

A single image uses its filename stem as ID:

```bash
python submission/predict.py --checkpoint submission/model.safetensors \
  --baseline submission/baseline.safetensors --encoder-dir submission/encoder \
  --input images/urban/001.png --output predictions/single --steps 4 --device cpu
```

Run the same weights at K=1,2,4; each output directory must be new or empty:

```bash
for k in 1 2 4; do
  python submission/predict.py --checkpoint submission/model.safetensors \
    --baseline submission/baseline.safetensors --encoder-dir submission/encoder \
    --input images --output "predictions/k${k}" --steps "$k" --device cuda
done
```

Diagnostic interventions, without changing or training weights:

```bash
for mode in reset-state no-mask-feedback; do
  python submission/predict.py --checkpoint submission/model.safetensors \
    --baseline submission/baseline.safetensors --encoder-dir submission/encoder \
    --input images --output "predictions/${mode}" --steps 8 --device cuda \
    --save-trace --ablation "$mode"
done
```

`--steps` accepts 0 through 8. K=0 returns the unchanged frozen baseline.
Only the CLI owns K; the model methods never receive it. `--seed` defaults to
0, `--device` to cpu and `--ablation` to none. Unlike the starter demo, this
entry point requires trained weights and has no `--demo` option.

Reset-state reruns the learned initializer on the original features/logits
before every update. No-mask-feedback supplies the original logits as the
step's previous-logits argument at every update. Because this argument is
also the residual base, that intervention produces y0 + delta_t at each step;
the hidden state still carries forward. Diagnostic ablations are not official
leaderboard entries.

## Outputs and validation

For directory input `images/urban/001.png`:

```text
predictions/k4/
  probabilities/urban/001.npy  # finite float32 HxW probabilities in [0,1]
  masks/urban/001.png          # uint8 0/255, probability >= 0.5
  road_masks/urban/001.png     # TA output: uint8 0/1, same threshold and shape
  trace/k0/urban/001.npy       # only with --save-trace; all k0 ... k4
  run.json
```

The TA consumes road_masks; probabilities and 0/255 masks remain optional
compatibility outputs. The reference evaluator consumes probabilities, not
PNGs or logits. The final probability
map equals trace/kK when traces are requested. Duplicate relative IDs, unsupported
or empty inputs, nonfinite logits and occupied output directories are rejected.
The core is counted and parameter identity/storage is checked at every update.

`run.json` retains the starter protocol identifier and all starter field names.
It adds encoder file/bundle hashes, image count and per-image peak allocated
CUDA bytes. `baseline_sha256` hashes the explicit probe safetensors file;
encoder hashes separately identify the remaining frozen baseline. The source
hash covers submission and reused project Python sources. CPU peak CUDA memory
is null. `mode`, `phases`, `encoder_release` and cache-size/cleanup fields record
two-phase or single-pass execution. Phase times include model loading and the
respective phase's I/O; per-image times sum that image's encoding and
probe/refiner/CPU trace transfer, excluding cache/output writes and loading.
Single-pass phase times aggregate interleaved encoding/refinement work.
Encoder release records allocated and reserved CUDA bytes before and after
deletion/collection/empty_cache. No warmup is applied.

The course `evaluate.py` requires both a probability directory and run.json.
The new full check runs each requested K separately without traces, calls the
unchanged evaluator immediately and deletes probabilities before the next run.

## Default Midway model and training provenance

The baseline uses frozen DINOv3 ViT-L/16 web features [B,1024,64,64], then a
frozen BatchNorm2d and 1x1 probe with bilinear upsampling. The float32 refiner
projects image tokens and 16x16 sigmoid-answer patches to width 256, adds fixed
2D positions, and repeatedly calls one shared pre-LN eight-head transformer
block. A smooth convolutional upsampling head predicts an additive dense
correction. The 1,193,025 student parameters are reused for every update.

The selected refiner was trained at git commit
`5e931314fb6bd52fb02a81ffc7faafe0bc9bcd79` using:

```bash
PYTHONPATH="$PWD/src" python scripts/train_refiner.py \
  --head-type conv_upsample --epochs 10 --batch-size 4 --lr 3e-4 \
  --k-train 4 --seed 0 --device cuda --select-every 1 --select-per-domain 100 \
  --selection-ks 1:0.25,2:0.25,4:0.5 --val-split configs/val_split_seed 0.json \
  --eval-extra --eval-k 1,2,4,6,8 \
  --out-dir results/exp/e0_v2_s0 --ckpt-dir runs/exp/e0_v2_s0
```

Other saved settings: AdamW weight decay 0.01, BCE positive weight 4,
500-step linear warmup followed by cosine decay, gradient clipping 1.0,
width 256, one transformer block, eight heads, MLP ratio 4 and patch 16.
Checkpoint selection uses Val-sel only; Val-rep is a disjoint report split.
The selected checkpoint is epoch 7, rather than the final epoch 10.

## Code sources and full acceptance job

The new submission adapters and CLI are student-written. They reuse this
project's `src/looproad/models/refiner.py`, `models/linear_probe.py` and
`encoders/huggingface.py`; PyTorch supplies SDPA/torchvision and Hugging Face
Transformers loads the explicit local DINOv3 weights. Encoder source:
`facebook/dinov3-vitl16-pretrain-lvd1689m`.

Behavior is aligned to the read-only course starter `predict.py:40-78,83-106,
129-154`, `baseline.py:1-6`, and `README.md:45-66,98-114`. No course starter
implementation is copied or imported by inference. Existing project code was
developed with AI coding assistance and reviewed through the listed tests;
team members remain responsible for understanding submitted code.

For the author's full SCC acceptance check, pass the explicit local encoder
directory through SGE's `-v` option (an exported login-shell variable alone
is not sufficient):

```bash
mkdir -p runs/logs
qsub -v EC523_ENCODER_DIR="$PWD/submission/encoder" jobs/submission_check.qsub
```

Run this manually from the repository root. The job captures SGE's original
node-local TMPDIR before sourcing env.sh, and puts all links, feature caches,
predictions, package ZIP and independent extraction there. It evaluates none
at K1/2/4/8 and reset-state at K8, without traces. After every evaluation it
deletes probabilities; only K4 road masks remain temporarily for comparison
against an independently unpacked K4 run with no repository PYTHONPATH.
Only report JSONs, run.json files and job.log persist under
`runs/submission_check/<JOB_ID>/`. Reserve 32 GiB of node-local free space.
All scratch work is removed even if the job fails.

## Build the small submission and separate encoder ZIP

Without checkpoint options, packaging uses the existing Midway safetensors
and the same 23-file small-package layout. It does not overwrite those weights.
The loader selects `bn_linear` or `conv_up` from baseline.safetensors metadata;
legacy exports without head metadata retain the `bn_linear` interpretation.

For the e6 seed-0 candidate, use the A1-i **conv_up** draft head (only the final
DINOv3 layer, draft epoch 6) and its paired refiner (seed 0, selected epoch 1):

```bash
python scripts/package_submission.py --no-encoder \
  --probe-checkpoint runs/draft_head/A1-i/best.pt \
  --refiner-checkpoint runs/exp/e6_convdraft_s0/best.pt \
  --out runs/submission_packages/e6_s0 \
  --scc-encoder-dir "<SCC_ENCODER_DIR>" --encoder-url "<ENCODER_ZIP_URL>"
```

This exports weights privately into the new package, adds the required
`src/looproad/models/draft_head.py`, and writes the actual head/epoch identity
near the top of the packaged README. No existing checkpoint or export changes.
The conv_up head is per-input BN, 1x1 projection, four bilinear x2 / 3x3
convolution / BN / GELU stages, and a final 1x1 logit projection. Its frozen
parameters are loaded strictly from safetensors; it runs in phase 2 on the
same cached float32 features. The two-phase loop and ablations are unchanged.

Use the Quick start loop for either package: `out_k1/road_masks/`,
`out_k2/road_masks/`, and `out_k4/road_masks/` are after exactly 1, 2, and 4
refinement rounds. Encoder acquisition and placeholders are unchanged.

```bash
python scripts/package_submission.py --no-encoder --out runs/submission_packages/gradescope \
  --scc-encoder-dir "<SCC_ENCODER_DIR>" --encoder-url "<ENCODER_ZIP_URL>"
python scripts/package_submission.py --encoder-only --out runs/submission_packages/encoder
```

Submit gradescope.zip to Gradescope; it is checked to be strictly below
95 MiB (95 * 2^20 bytes). Upload encoder.zip separately, then replace
<ENCODER_ZIP_URL> in the Quick start with a direct download URL. Do not upload
the encoder ZIP to Gradescope. The encoder ZIP contains exactly config.json,
preprocessor_config.json, model.safetensors and LICENSE.md at its root.
The small ZIP includes fetch_encoder.py, the SHA-256 manifest and LICENSE.md,
but omits all three encoder files. Without either flag, the packager retains
the original complete-package behavior for local/manual GPU checks.

Each command creates a copied directory and a sibling .zip file.
To fill the distributed Quick start, supply --scc-encoder-dir and
--encoder-url with the real deployment values at packaging time. Only the
copied/archived README is substituted; the repository README keeps its
placeholders, so personal paths and links do not enter git. Omitting a required deployment value makes Quick start validation fail.
The maintainer section remains unchanged, including its example placeholders. Encoder-only ZIPs have no README and need no substitutions.
All symlinks are dereferenced. The allowlist includes only inference Python
sources, documentation, requirements, tensor weights, encoder configs and any
local LICENSE files. It excludes env.sh, datasets, runtime runs, course code,
bytecode and unintended personal paths. Explicit deployment values may appear
only in the packaged README. Source modules named data contain only Python
code, not dataset files. Each payload file's size/SHA-256 and the ZIP's size
and SHA-256 are printed. `--out` must be outside the repository or under ignored
runs/. Include only the small generated ZIP in the hand-in, not a git archive
that omits the ignored refiner/probe weights. Do not place feature caches
inside the copied package.
