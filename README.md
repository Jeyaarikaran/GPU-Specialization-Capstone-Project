# CUDA Vision — CIFAR-10 Image Classification & GPU Benchmark Capstone

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-GPU%20Accelerated-76B900?logo=nvidia&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Run status](https://img.shields.io/badge/Recorded%20run-CUDA__RUN__COMPLETED-22863a) ![Test accuracy](https://img.shields.io/badge/Test%20accuracy-84.42%25-blue) ![FP32 inference](https://img.shields.io/badge/Peak%20speedup-41.80x-blue)

**CUDA at Scale — Final Capstone Project** | Deep Learning · Computer Vision · Parallel Computing

An end-to-end **PyTorch + CUDA** deep learning pipeline for **CIFAR-10** image classification, featuring Automatic Mixed Precision (AMP) training, independent test-set evaluation, controlled FP32 CPU-vs-CUDA inference benchmarking, reproducible artifact export, and an interactive **Streamlit** dashboard.

---

## Key Results Summary

Executed on an **NVIDIA Tesla T4** (`cuda:0`, Compute Capability `7.5`, CUDA `13.0`, PyTorch `2.14.1+cu130`):

| Metric | Recorded Value |
| :--- | :--- |
| **Run Status** | `CUDA_RUN_COMPLETED` |
| **Dataset Split** | `45,000` train / `5,000` validation / `10,000` test (CIFAR-10) |
| **Model Parameters** | `421,354` trainable parameters (`ImageClassifier`) |
| **Best Validation Accuracy** | **84.96%** (Epoch 10) |
| **Independent Test Accuracy** | **84.42%** (Macro Precision: `0.8434`, Macro Recall: `0.8442`, Macro F1: `0.8436`) |
| **Total Training Time (10 Epochs)** | `161.99 s` (AMP enabled; training epochs only) |
| **Peak GPU Memory Allocated (Training)** | `100.79 MiB` |
| **Peak GPU Inference Speedup (FP32)** | **41.80x** at batch size `32` (`1.57 ms` GPU vs `65.69 ms` CPU) |
| **Peak GPU Inference Throughput (FP32)** | **26,559.97 images/sec** at batch size `128` (`4.82 ms` GPU vs `168.96 ms` CPU) |
| **CPU vs GPU Prediction Parity** | **100.0%** class agreement across all batches (max `|Δlogit| ≤ 6.68e-06`) |

---

## Table of Contents

- [Project Overview](#project-overview)
- [Project Structure](#project-structure)
- [Dataset and Preprocessing](#dataset-and-preprocessing)
- [System Architecture](#system-architecture)
- [Model Architecture](#model-architecture)
- [Training & Evaluation Pipeline](#training--evaluation-pipeline)
- [CUDA Implementation and Optimization](#cuda-implementation-and-optimization)
- [Setup & Installation](#setup--installation)
- [Google Colab Execution](#google-colab-execution)
- [Usage](#usage)
- [Hardware & Software Environment](#hardware--software-environment)
- [Training Results & Output Images](#training-results--output-images)
- [Test Evaluation & Confusion Analysis](#test-evaluation--confusion-analysis)
- [CPU vs CUDA GPU Benchmark](#cpu-vs-cuda-gpu-benchmark)
- [Streamlit Interactive Dashboard](#streamlit-interactive-dashboard)
- [Generated Artifacts](#generated-artifacts)
- [Evaluation Methodology and Metric Interpretation](#evaluation-methodology-and-metric-interpretation)
- [Benchmark Methodology and Formulas](#benchmark-methodology-and-formulas)
- [Execution Evidence and Validation](#execution-evidence-and-validation)
- [Dashboard Usage Guide](#dashboard-usage-guide)
- [Troubleshooting](#troubleshooting)
- [Capstone Submission and GitHub Workflow](#capstone-submission-and-github-workflow)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Conclusion](#conclusion)
- [References](#references)

---

## Project Overview

### Problem statement

Image classification requires repeated convolution, matrix multiplication, activation and normalization operations over large batches of images. Training and inference can be computationally expensive on conventional CPUs. This project investigates how NVIDIA CUDA, accessed through PyTorch, can accelerate a complete computer vision pipeline while preserving classification quality and numerical consistency.

The project addresses two related questions:

1. Can a compact CNN achieve useful classification performance across ten object categories using GPU-accelerated training?
2. How do CPU and CUDA GPU inference latency and throughput change when the number of images per batch increases, under a controlled FP32 comparison?

### Objectives

- Implement a custom CNN rather than relying on a pretrained classification service.
- Use an actual CUDA device for model training, tensor operations and inference.
- Apply mixed-precision training, validation-based checkpoint selection and reproducible data splits.
- Evaluate generalization on the independent CIFAR-10 test set.
- Quantify CPU/GPU inference latency, throughput, speedup and prediction agreement.
- Produce reusable checkpoints, visualizations, machine-readable metrics and execution logs.
- Expose classification and recorded results through a Streamlit application.

### Technology stack

| Component | Technology | Responsibility |
| :--- | :--- | :--- |
| Language | Python | Modular implementation and CLI |
| Deep learning | PyTorch | CNN, autograd, optimizers and tensor operations |
| GPU acceleration | CUDA and cuDNN through PyTorch | GPU-backed convolution and other tensor computations |
| Dataset | Torchvision / CIFAR-10 | Download, transforms and data loading |
| Analysis | NumPy, Pandas, Scikit-learn | Numerical statistics and classification metrics |
| Visualization | Matplotlib | Training, evaluation and benchmark plots |
| Application | Streamlit, Pillow | Interactive image upload and inference |
| Evidence | CSV, JSON, PNG, TXT, PTH | Reproducible submission artifacts |

### Scope

This project uses CUDA-backed libraries, as permitted by the capstone assignment. It does **not** implement custom CUDA C/C++ kernels, perform multi-GPU training, or claim a measured training speedup over CPU. The reported speedup refers to the specific inference benchmark described below.

---

## Project Structure

```text
CUDA-Capstone-Final-Submission/
├── README.md                           # Project documentation
├── .gitignore                          # Excludes dataset, caches and smoke-test artifacts
├── GPU_Capstone.ipynb                  # Notebook execution guide
├── main.py                              # CLI orchestrator: training, evaluation, benchmarking & JSON export
├── model.py                             # Compact 3-stage CNN (ImageClassifier) and checkpoint loader
├── train.py                             # AMP GPU training loop, CosineAnnealingLR, best checkpointing & plots
├── evaluate.py                          # Test evaluation, per-class metrics, confusion matrix & sample grid
├── benchmark.py                         # Controlled FP32 CPU vs CUDA GPU latency & logit-parity benchmark
├── utils.py                             # Deterministic CIFAR-10 splits, augmentations, logging & nvidia-smi info
├── app.py                               # Streamlit UI for live image inference and results inspection
├── requirements.txt                     # Python dependencies
├── data/                               # Generated on download; not included in submission ZIP
├── models/
│   └── trained_model.pth                # Best validation checkpoint (Epoch 10, 84.96% val acc)
└── results/
    ├── training_accuracy.png            # Training vs validation accuracy curve
    ├── training_loss.png                # Training vs validation cross-entropy loss curve
    ├── confusion_matrix.png             # 10x10 CIFAR-10 test confusion matrix heatmap
    ├── sample_predictions.png           # 4x4 grid of test samples with true/predicted labels & confidences
    ├── cpu_gpu_comparison.png           # FP32 CPU vs CUDA GPU median latency bar chart
    ├── results_summary.json             # Complete structured run summary
    ├── hardware_information.json        # Python, PyTorch, CUDA, cuDNN & nvidia-smi telemetry
    ├── gpu_information.txt              # Plain-text hardware report
    ├── execution_log.txt                # Timestamped execution log
    ├── training_history.csv             # Per-epoch learning rate, loss, accuracy, timing & throughput
    ├── classification_report.csv        # Per-class precision, recall, F1-score & support
    ├── confusion_matrix.csv             # Raw 10x10 confusion counts
    ├── test_predictions.csv             # Per-sample actual label, predicted label & softmax confidence
    └── performance_comparison.csv       # Batch-level CPU vs GPU latency, throughput, speedup & logit diff
```

---

## Dataset and Preprocessing

The dataset is [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), consisting of 60,000 color images of size 32 × 32 pixels across ten mutually exclusive categories.

| Split | Image count | Role |
| :--- | ---: | :--- |
| Training | 45,000 | Optimize network parameters |
| Validation | 5,000 | Select the best checkpoint |
| Test | 10,000 | Evaluate the selected model independently |
| Total | 60,000 | Complete dataset |

Class indices in the implementation are:

| Index | Class | Index | Class |
| ---: | :--- | ---: | :--- |
| 0 | airplane | 5 | dog |
| 1 | automobile | 6 | frog |
| 2 | bird | 7 | horse |
| 3 | cat | 8 | ship |
| 4 | deer | 9 | truck |

The original 50,000 training images are partitioned using a seeded permutation (`42`). Training and validation subsets use the same underlying source images but separate index sets and separate transform pipelines. The original 10,000 test images are not used to select model weights.

Training transforms: random crop with four-pixel padding, random horizontal flip, conversion to tensor, and channel-wise normalization. Validation and test transforms omit random augmentation.

This distinction prevents augmentation noise during evaluation and avoids using the test set for model selection. The split is seeded, not explicitly stratified. The original dataset contains 1,000 test images per class.

## System Architecture

```mermaid
flowchart TD
    A["CIFAR-10: 60,000 RGB images"] --> B["Seeded split and preprocessing"]
    B --> C["45,000 training images"]
    B --> D["5,000 validation images"]
    B --> E["10,000 independent test images"]
    C --> F["CNN training on CUDA with AMP"]
    D --> G["Validation accuracy"]
    F --> G
    G --> H["Best checkpoint: trained_model.pth"]
    H --> I["Independent test evaluation"]
    E --> I
    H --> J["Controlled FP32 CPU/GPU benchmark"]
    H --> K["Streamlit image inference"]
    I --> L["CSV reports and visualizations"]
    J --> L
    L --> M["Submission evidence and dashboard reports"]
    L --> K
```

`main.py` coordinates the pipeline. Dataset preparation and hardware reporting are separated from model definition, training, evaluation and benchmarking so that individual modules can be inspected and extended without rewriting the entire application.

---

## Model Architecture

`ImageClassifier` (defined in `model.py`) is a compact 6-convolution-layer CNN designed for `32×32` RGB CIFAR-10 images (`421,354` trainable parameters):

1. **Input:** `(N, 3, 32, 32)` tensors normalized with CIFAR-10 channel statistics:
   - `MEAN = (0.4914, 0.4822, 0.4465)`
   - `STD  = (0.2470, 0.2435, 0.2616)`
2. **Feature Extractor (`self.features`):** 3 convolutional stages (`3 → 32 → 64 → 128` channels). Each stage consists of:
   - `Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)` + `BatchNorm2d` + `ReLU(inplace=True)`
   - `Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)` + `BatchNorm2d` + `ReLU(inplace=True)`
   - `MaxPool2d(kernel_size=2)` (`32×32 → 16×16 → 8×8 → 4×4`)
3. **Classifier Head (`self.classifier`):**
   - `AdaptiveAvgPool2d((2, 2))` → `Flatten()` (`512` features)
   - `Linear(512, 256)` → `ReLU(inplace=True)` → `Dropout(0.3)` → `Linear(256, 10)`


### Layer-by-layer tensor dimensions

| Stage | Operation | Output shape (excluding batch) |
| :--- | :--- | :--- |
| Input | Normalized RGB image | 3 × 32 × 32 |
| Block 1 | Two convolution + BN + ReLU sequences, max pool | 32 × 16 × 16 |
| Block 2 | Two convolution + BN + ReLU sequences, max pool | 64 × 8 × 8 |
| Block 3 | Two convolution + BN + ReLU sequences, max pool | 128 × 4 × 4 |
| Pool | Adaptive average pooling | 128 × 2 × 2 |
| Flatten | Feature vector | 512 |
| Dense | Linear, ReLU, dropout | 256 |
| Output | Linear classifier | 10 logits |

Convolution extracts spatial features, batch normalization helps stabilize training, and max pooling reduces spatial dimensions. Adaptive pooling creates a fixed-size feature representation for the classifier. Dropout regularizes the dense layer during training. The final layer produces raw logits: cross-entropy consumes those directly, while softmax is used to present prediction scores during inference.

The architecture is compact enough for the project to demonstrate GPU execution without requiring a large pretrained model.

---

## Training & Evaluation Pipeline

1. **Deterministic Data Split (`utils.py`):**
   - The `50,000` CIFAR-10 training images are shuffled with `seed=42` and split into `45,000` training images and `5,000` validation images.
   - Training uses `RandomCrop(32, padding=4)` and `RandomHorizontalFlip()`; validation and the `10,000`-image test set use deterministic normalization only.
2. **CUDA AMP Training (`train.py`):**
   - Uses `CrossEntropyLoss`, `AdamW(lr=0.001, weight_decay=1e-4)`, and `CosineAnnealingLR(T_max=epochs)`.
   - Enables `torch.autocast` and `torch.amp.GradScaler('cuda')` on CUDA devices (unless `--no-amp` is passed).
   - Saves `models/trained_model.pth` whenever validation accuracy improves, storing `model_state_dict`, class names, normalization constants, epoch index, validation accuracy, and dataset tag.
3. **Independent Test Evaluation (`evaluate.py`):**
   - Reloads the best validation checkpoint via `load_model(..., weights_only=True)` and evaluates on the unseen `10,000`-image CIFAR-10 test split.
4. **Fair FP32 CPU vs CUDA GPU Benchmark (`benchmark.py`):**
   - Clones identical FP32 weights onto CPU and CUDA GPU, temporarily disables TF32 (`allow_tf32 = False` for matmul and cuDNN) for strict FP32 numerical parity, and measures device-resident forward passes using synchronized `time.perf_counter()` timers across batch sizes `(1, 32, 128, 256)` (`warmup=5`, `repeats=15`).
   - Verifies numerical consistency between CPU and GPU logits (`max_abs_logit_difference` and `prediction_agreement_pct`).

---

## CUDA Implementation and Optimization

GPU use is explicit in the source code. `main.py` selects `cuda:0`, moves the model onto the selected device, and fails if CUDA is requested but unavailable.

```python
# From the pipeline's device selection and training logic
device = torch.device("cuda:0")
model = ImageClassifier().to(device)

# Within the training loop
inputs = inputs.to(device, non_blocking=True)
labels = labels.to(device, non_blocking=True)
```

### Mixed precision

The training loop uses `torch.autocast` and a CUDA gradient scaler. A simplified excerpt of the actual training logic is shown below (inside the loop, with the existing model, optimizer, criterion and scaler):

```python
optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type=device.type, enabled=amp):
    logits = model(inputs)
    loss = criterion(logits, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

AMP allows supported operations to use lower precision while maintaining suitable precision for other operations. Gradient scaling helps protect small gradients from underflow. AMP is enabled for the recorded run, but no separate FP32-training baseline was collected to isolate its contribution.

### Data movement and timing

- CUDA data loaders enable pinned host memory.
- Inputs and labels are transferred with `non_blocking=True`.
- DataLoader workers can be configured independently of the model.
- GPU synchronization is used around timed sections because CUDA execution is asynchronous.
- `torch.cuda.max_memory_allocated()` records peak PyTorch tensor allocations; it does not represent all process or device memory usage.

### Reproducibility

Python, NumPy and PyTorch RNGs are seeded, and the data split uses a seeded generator. cuDNN benchmarking is disabled. These controls improve repeatability, but exact numerical reproducibility across hardware, drivers and library versions is not guaranteed.

### Training configuration

| Hyperparameter | Recorded value or implemented configuration |
| :--- | :--- |
| Epochs | 10 |
| Batch size | 128 |
| Initial learning rate | 0.001 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| LR schedule | CosineAnnealingLR |
| Loss | CrossEntropyLoss |
| Dropout | 0.3 |
| Seed | 42 |
| Mixed precision | Enabled |
| Best-checkpoint criterion | Validation accuracy |
| Benchmark precision | FP32, TF32 disabled |

---

## Setup & Installation

### Prerequisites
- Python `3.10+` (verified on Python `3.13.16`)
- NVIDIA GPU + CUDA driver + CUDA-enabled PyTorch/Torchvision build (for GPU training and benchmarking; Google Colab GPU runtimes include compatible CUDA PyTorch builds by default)

### Install Dependencies

Install a matching CUDA-enabled `torch` and `torchvision` build for your platform if not already installed, then install the remaining dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Core packages required:
- `torch>=2.4`, `torchvision>=0.19`
- `numpy>=1.24`, `pandas>=2.0`, `matplotlib>=3.7`, `scikit-learn>=1.3`, `Pillow>=10.0`
- `streamlit>=1.32`

---

## Google Colab Execution

The repository can be opened through its included `GPU_Capstone.ipynb` notebook or by running the following cells in a new notebook. Select **Runtime → Change runtime type → GPU** and connect before running GPU tests. GPU allocation is subject to availability.

### Step 1 — Verify real CUDA computation

```python
import shutil
import subprocess
import torch

smi = shutil.which("nvidia-smi")
if smi:
    subprocess.run([smi], check=False)

print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA unavailable: check runtime allocation"
x = torch.ones((32, 32), device="cuda")
y = x @ x
torch.cuda.synchronize()
assert y.is_cuda and y[0, 0].item() == 32
print("GPU:", torch.cuda.get_device_name(0))
```

If this test fails, do not continue with a final GPU run. CPU-only execution is not equivalent to the required CUDA evidence.

### Step 2 — Upload and extract the submission ZIP

Alternatively, clone the public repository using its actual URL (`git clone <repository-url>`). If using the submission ZIP instead, use the following cell in Colab. The supplied final ZIP has source files at its root.

```python
from google.colab import files
from pathlib import Path
import zipfile
import os

project = Path("/content/CUDA-Capstone-Final-Submission")
project.mkdir(parents=True, exist_ok=True)
os.chdir("/content")
uploaded = files.upload()
archives = [name for name in uploaded if name.lower().endswith(".zip")]
assert len(archives) == 1, "Select exactly one project ZIP"
with zipfile.ZipFile(archives[0]) as archive:
    assert archive.testzip() is None, "Corrupt ZIP"
    for member in archive.infolist():
        target = (project / member.filename).resolve()
        if not target.is_relative_to(project.resolve()):
            raise ValueError("Unsafe archive path")
    archive.extractall(project)

assert (project / "main.py").is_file()
os.chdir(project)
print("Working directory:", Path.cwd())
```

Only extract a ZIP from a trusted source. Uploading the final submission includes the recorded model and results; back these up before rerunning with the same output paths.

### Step 3 — Install additional dependencies

Colab generally supplies a matching CUDA-enabled PyTorch and torchvision pair. Preserve that installation where possible.

```python
%pip install numpy pandas matplotlib scikit-learn Pillow streamlit
```

If using a local environment, install the platform-appropriate PyTorch and torchvision build from [PyTorch installation instructions](https://pytorch.org/get-started/locally/) before running the remaining requirements.

### Step 4 — Download and verify the dataset

```python
from torchvision.datasets import CIFAR10

train_source = CIFAR10(root="data", train=True, download=True)
test_source = CIFAR10(root="data", train=False, download=True)

assert len(train_source) == 50000
assert len(test_source) == 10000
print(train_source.classes)
del train_source, test_source
```

Torchvision checks existing dataset files and can reuse a valid local copy. The main program also downloads the dataset if necessary, so this separate step is optional.

### Step 5 — Execute a fresh GPU run

```python
import sys
import subprocess

subprocess.run([
    sys.executable, "-u", "main.py",
    "--device", "cuda", "--epochs", "10",
    "--batch-size", "128", "--workers", "0"
], check=True)
```

Zero data loader workers are a conservative notebook setting; the CLI default is two. Actual results and timing may differ from the recorded run. To preserve the original evidence, optionally append `--results-dir results/reproduction --model-path models/reproduction.pth` to the command and adjust the display paths accordingly.

### Step 6 — Inspect generated reports

```python
import json
import pandas as pd
from pathlib import Path
from IPython.display import Image, display

results_dir = Path("results")
summary = json.loads((results_dir / "results_summary.json").read_text())
assert summary["status"] == "CUDA_RUN_COMPLETED"
assert summary["gpu_benchmark_performed"]
print(json.dumps(summary, indent=2))
display(pd.read_csv(results_dir / "performance_comparison.csv"))

for graph in sorted(results_dir.glob("*.png")):
    display(Image(filename=str(graph)))
```

For a local Jupyter notebook, use the same Python code after setting the working directory to the extracted project folder. The `google.colab.files` upload/download functions are Colab-specific.

---

## Usage

### 1. Run Full CUDA Training, Evaluation & Benchmark

```bash
python main.py
```

By default, `main.py` enforces GPU execution (exits if CUDA is unavailable unless `--allow-cpu` or `--smoke-test` is specified), downloads CIFAR-10 to `data/` if missing, trains for `10` epochs with `batch_size=128`, evaluates on the test set, benchmarks CPU vs GPU, and writes outputs to `results/` and `models/trained_model.pth`.

### 2. Useful CLI Options (`main.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--epochs` | `10` | Number of training epochs |
| `--batch-size` | `128` | Mini-batch size for data loaders |
| `--lr` | `0.001` | Initial AdamW learning rate |
| `--workers` | `2` | DataLoader worker processes |
| `--cpu-threads` | `min(4, cpu_count)` | PyTorch CPU intra-op threads (`torch.set_num_threads`) |
| `--seed` | `42` | Random seed for split and initialization |
| `--data-dir` | `data` | CIFAR-10 dataset directory |
| `--results-dir` | `results` | Output directory (or `results/smoke` in smoke mode) |
| `--model-path` | `models/trained_model.pth` | Checkpoint path (or `models/smoke_model.pth` in smoke mode) |
| `--device` | `auto` | Device selection: `auto`, `cuda`, or `cpu` |
| `--allow-cpu` | `False` | Permit CPU-only run outside `--smoke-test` |
| `--no-amp` | `False` | Disable Automatic Mixed Precision on CUDA |
| `--warmup` | `5` | Benchmark warmup iterations per batch size |
| `--repeats` | `15` | Timed benchmark iterations per batch size |
| `--smoke-test` | `False` | Fast synthetic `FakeData` pipeline test (writes to `results/smoke/`) |

Examples:

```bash
# Explicit CUDA run with custom epochs
python main.py --device cuda --epochs 10 --batch-size 128

# Synthetic smoke test (development sanity check only; isolated from results/)
python main.py --smoke-test --epochs 1 --batch-size 16

# CPU-only development run
python main.py --device cpu --allow-cpu
```

### 3. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

Optional environment overrides:
- `CAPSTONE_MODEL` (default: `models/trained_model.pth`)
- `CAPSTONE_RESULTS` (default: `results`)

---

## Hardware & Software Environment

Captured automatically in `results/hardware_information.json` and `results/gpu_information.txt`:

- **GPU:** NVIDIA Tesla T4 (`15,637,086,208` bytes reported by PyTorch; `15,360 MiB` reported by nvidia-smi, Compute Capability `7.5`)
- **NVIDIA Driver / CUDA / cuDNN:** Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`
- **PyTorch / Torchvision:** `2.14.1+cu130` / `0.29.1+cu130`
- **OS & CPU:** `Linux-6.6.159+-x86_64-with-glibc2.39`, `2` logical CPU cores (`cpu_threads=2`)
- **Python:** `3.13.16`

---

## Training Results & Output Images

### Training & Validation Curves

Training ran for `10` epochs (`161.99 s` summed training-epoch time, excluding validation, dataset download, independent testing and benchmarking; AMP enabled) with cosine learning rate decay from `0.001` down to `2.45e-05`. Validation accuracy improved overall, from `60.52%` at Epoch 1 to a peak of **`84.96%`** at Epoch 10, with a temporary drop at epoch 4.

| Training & Validation Accuracy | Training & Validation Loss |
| :---: | :---: |
| ![Training and Validation Accuracy](results/training_accuracy.png) | ![Training and Validation Cross-Entropy Loss](results/training_loss.png) |

### Epoch-by-Epoch Training History (`results/training_history.csv`)

| Epoch | Learning Rate | Train Loss | Train Acc (%) | Val Loss | Val Acc (%) | Train Time (s) | Val Time (s) | Train Throughput (img/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.001000` | `1.4214` | `47.46%` | `1.1155` | `60.52%` | `18.22` | `1.08` | `2,469.71` |
| 2 | `0.000976` | `0.9864` | `64.66%` | `0.8561` | `69.72%` | `15.81` | `0.97` | `2,847.08` |
| 3 | `0.000905` | `0.8098` | `71.36%` | `0.8251` | `71.96%` | `15.94` | `0.97` | `2,823.01` |
| 4 | `0.000794` | `0.7096` | `75.13%` | `0.9093` | `70.58%` | `15.87` | `1.55` | `2,835.10` |
| 5 | `0.000655` | `0.6350` | `77.95%` | `0.6158` | `79.38%` | `16.25` | `0.98` | `2,768.48` |
| 6 | `0.000500` | `0.5690` | `80.21%` | `0.5686` | `81.02%` | `15.93` | `0.97` | `2,824.21` |
| 7 | `0.000345` | `0.5198` | `81.97%` | `0.4966` | `82.84%` | `15.80` | `0.97` | `2,848.68` |
| 8 | `0.000206` | `0.4748` | `83.74%` | `0.4783` | `83.76%` | `16.34` | `1.51` | `2,754.50` |
| 9 | `0.000095` | `0.4427` | `84.75%` | `0.4582` | `84.46%` | `15.97` | `0.97` | `2,818.43` |
| 10 | `0.000024` | `0.4226` | `85.44%` | `0.4444` | **`84.96%`** | `15.86` | `1.00` | `2,837.49` |

---

## Test Evaluation & Confusion Analysis

Evaluated on the `10,000` independent CIFAR-10 test images (`1,000` per class), the best checkpoint achieved **`84.42%` overall accuracy** and **`0.8436` macro F1**.

### Confusion Matrix & Sample Test Predictions

| Test Confusion Matrix | Sample Test Predictions (First 16 Images) |
| :---: | :---: |
| ![Test Confusion Matrix](results/confusion_matrix.png) | ![Sample Test Predictions](results/sample_predictions.png) |

**Visual Observations:**
- **Strongest classes:** Vehicle categories perform best — `automobile` (`937/1000`, `0.9370` F1), `ship` (`925/1000`, `0.9158` F1), and `truck` (`923/1000`, `0.9134` F1).
- **Primary error mode:** Fine-grained visual overlap between `cat` and `dog` (`129` cats predicted as `dog`, and `111` dogs predicted as `cat`), plus `bird` confusions with `airplane` (`58`) and `deer` (`52`).
- **Sample grid (`results/sample_predictions.png`):** `14` of the first `16` test samples are classified correctly (green titles, many at `94%–100%` softmax confidence); the two misclassifications shown in red are `test_index=3` (`airplane` → `ship` at `58%`) and `test_index=7` (`frog` → `bird` at `54%`).

### Per-Class Classification Report (`results/classification_report.csv`)

| Class / Metric | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `airplane` | `0.8365` | `0.8700` | `0.8529` | `1,000` |
| `automobile` | `0.9370` | `0.9370` | `0.9370` | `1,000` |
| `bird` | `0.7705` | `0.7690` | `0.7698` | `1,000` |
| `cat` | `0.7384` | `0.6860` | `0.7112` | `1,000` |
| `deer` | `0.8247` | `0.8280` | `0.8263` | `1,000` |
| `dog` | `0.7648` | `0.7740` | `0.7694` | `1,000` |
| `frog` | `0.8663` | `0.8750` | `0.8706` | `1,000` |
| `horse` | `0.8851` | `0.8550` | `0.8698` | `1,000` |
| `ship` | `0.9069` | `0.9250` | `0.9158` | `1,000` |
| `truck` | `0.9040` | `0.9230` | `0.9134` | `1,000` |
| **Macro Avg (Overall Acc: 84.42%)** | **`0.8434`** | **`0.8442`** | **`0.8436`** | **`10,000`** |

---

## CPU vs CUDA GPU Benchmark

Benchmark scope (`benchmark.py`): FP32 forward pass on device-resident inputs `(batch_size, 3, 32, 32)` with TF32 disabled, `warmup=5`, `repeats=15`, and `2` CPU threads (excludes disk loading and host-to-device transfers).

![FP32 CPU vs CUDA GPU Inference Latency](results/cpu_gpu_comparison.png)

### Latency, Throughput & Numerical Parity (`results/performance_comparison.csv`)

| Batch Size | CPU Median (ms) | CPU p95 (ms) | CPU Throughput (img/s) | GPU Median (ms) | GPU p95 (ms) | GPU Throughput (img/s) | Speedup | Max Abs Logit Diff | Prediction Agreement |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `5.29` | `8.99` | `189.06` | `1.14` | `1.35` | `876.57` | **4.64x** | `2.26e-06` | `100.0%` |
| **32** | `65.69` | `178.54` | `487.15` | `1.57` | `2.82` | `20,361.49` | **41.80x** | `4.29e-06` | `100.0%` |
| **128** | `168.96` | `196.13` | `757.56` | `4.82` | `4.84` | **`26,559.97`** | **35.06x** | `4.77e-06` | `100.0%` |
| **256** | `364.95` | `617.58` | `701.47` | `11.12` | `11.17` | `23,028.72` | **32.83x** | `6.68e-06` | `100.0%` |

**Key Observations:**
- At batch size `1`, kernel-launch overhead limits speedup to `4.64x`.
- At batch sizes `32`–`256`, the GPU shows substantially higher throughput on this workload: latency drops from `65.69–364.95 ms` on CPU down to `1.57–11.12 ms` on the Tesla T4, yielding **`32.83x–41.80x` speedups** and up to **`26,559.97 images/sec`** at batch `128`.
- The predicted class agrees for every benchmark input (`100.0%` argmax agreement across the tested synthetic batches, with maximum absolute logit differences below `7e-06`).

---

## Streamlit Interactive Dashboard

`app.py` provides a two-tab web UI (`CUDA Vision — Image Classification`):

1. **Image prediction:**
   - Upload any `.png`, `.jpg`, `.jpeg`, or `.webp` image (up to `25` megapixels, EXIF-orientation corrected and resized to `32×32`).
   - Displays the predicted CIFAR-10 class, top softmax score, and a sorted bar chart of all 10 class scores.
   - Includes a clear disclaimer that the model only knows the 10 CIFAR-10 categories and softmax scores are uncalibrated.
2. **Training & benchmark reports:**
   - Displays run status, device summary, test accuracy, macro F1, best epoch, all five visualization plots (`training_accuracy.png`, `training_loss.png`, `confusion_matrix.png`, `cpu_gpu_comparison.png`, `sample_predictions.png`), and interactive tables for `performance_comparison.csv` and `classification_report.csv`.

---

## Generated Artifacts

| File | Description |
| :--- | :--- |
| `models/trained_model.pth` | Best validation-accuracy checkpoint with normalization stats and class labels |
| `results/results_summary.json` | Machine-readable aggregate of config, training, evaluation & benchmark metrics |
| `results/hardware_information.json` | System, Python, PyTorch, CUDA/cuDNN & `nvidia-smi` JSON dump |
| `results/gpu_information.txt` | Human-readable copy of `hardware_information.json` |
| `results/execution_log.txt` | Full timestamped console and file log of the run |
| `results/training_history.csv` | Per-epoch training/validation metrics and throughput |
| `results/classification_report.csv` | Per-class precision, recall, F1, and support |
| `results/confusion_matrix.csv` | `10×10` confusion matrix counts |
| `results/test_predictions.csv` | Predictions and softmax confidence for all `10,000` test images |
| `results/performance_comparison.csv` | CPU vs CUDA GPU benchmark metrics across batch sizes `1, 32, 128, 256` |
| `results/*.png` | Five publication-ready charts rendered at `160 dpi` |


---

## Evaluation Methodology and Metric Interpretation

The independent evaluation uses the selected checkpoint and the complete CIFAR-10 test set. Inference runs without gradient updates. The recorded 84.42% accuracy corresponds to **8,442 correct predictions and 1,558 incorrect predictions** out of 10,000 images.

| Metric | Definition |
| :--- | :--- |
| Accuracy | Correct predictions / total test samples |
| Precision | True positives / (true positives + false positives) |
| Recall | True positives / (true positives + false negatives) |
| F1-score | Harmonic mean of precision and recall |
| Macro average | Unweighted mean of the per-class metric |
| Support | Number of true samples in each class |

The confusion matrix provides more diagnostic detail than accuracy alone. Its rows represent actual classes and its columns represent predicted classes. Diagonal entries represent correct predictions. The cat/dog confusion suggests that distinguishing visually similar animal categories remains challenging at the input resolution of 32 × 32.

The final epoch training accuracy is 85.44%, compared with 84.96% validation accuracy. This small gap is encouraging for this recorded split, but it does not establish generalization beyond CIFAR-10. Further experiments with different seeds and datasets would be necessary.

## Benchmark Methodology and Formulas

The benchmark is an inference-only comparison, not a comparison of training times. Both devices receive the same FP32 model weights and equivalent seeded random input tensors. Inputs are already resident on the target device before timing begins.

```text
For each batch size in [1, 32, 128, 256]:
    Generate a seeded input tensor
    Warm up each model for 5 iterations
    Measure 15 synchronized forward passes on each device
    Calculate median latency and 95th percentile latency
    Calculate throughput and CPU/GPU speedup
    Compare CPU and GPU logits and predicted classes
```

| Quantity | Calculation |
| :--- | :--- |
| Median latency | Median of the 15 measured forward-pass times (ms) |
| p95 latency | 95th percentile of the measured forward-pass times (ms) |
| Throughput (images/s) | Batch size × 1,000 / median latency (ms) |
| Speedup | CPU median latency / GPU median latency |
| Maximum absolute logit difference | Maximum absolute difference between corresponding CPU and GPU logits |
| Prediction agreement | Matching argmax predictions / batch size × 100 |

For example, the recorded batch-32 timings give approximately `65.6883 / 1.5716 = 41.80×`. Batch 128 provides the highest recorded throughput, approximately 26,560 images/s. A larger batch does not guarantee higher throughput: batch 256 has lower throughput in this experiment.

The numerical agreement test uses the benchmark's random inputs, not every test image. The recorded 100% agreement does not imply bitwise-identical logits, universal CPU/GPU equivalence, or 100% classification accuracy.

**Fair comparison boundaries:** the benchmark uses two CPU threads, a Tesla T4, identical weights, FP32, TF32 disabled, and device-resident inputs. It excludes host-to-device copies, disk loading, image decoding, preprocessing and dashboard overhead. The measured speedup must not be generalized to end-to-end application latency or to all GPUs and CPUs.

## Execution Evidence and Validation

The recorded run completed on December 2, 2026, as shown by the timestamps in the supplied execution log. The saved evidence includes actual training history, predictions for every test sample, benchmark statistics, hardware information and the selected checkpoint.

Start here:

- [Structured run summary](results/results_summary.json)
- [Execution log](results/execution_log.txt)
- [Hardware report](results/hardware_information.json)
- [GPU information](results/gpu_information.txt)
- [Training history](results/training_history.csv)
- [Classification report](results/classification_report.csv)
- [All test predictions](results/test_predictions.csv)
- [Confusion matrix data](results/confusion_matrix.csv)
- [Performance comparison](results/performance_comparison.csv)
- [Trained checkpoint](models/trained_model.pth)

The following check can be run from the repository root to verify the saved evidence without training the model again:

```python
import json
from pathlib import Path
import pandas as pd

root = Path("results")
summary = json.loads((root / "results_summary.json").read_text())
pred = pd.read_csv(root / "test_predictions.csv")
bench = pd.read_csv(root / "performance_comparison.csv")
history = pd.read_csv(root / "training_history.csv")

assert summary["status"] == "CUDA_RUN_COMPLETED"
assert summary["device"].startswith("cuda")
assert summary["gpu_benchmark_performed"] is True
assert len(pred) == summary["test_images"] == 10000
assert len(history) == summary["epochs"]
assert pred["test_index"].is_unique
accuracy = (pred["actual"] == pred["predicted"]).mean() * 100
assert abs(accuracy - summary["test_accuracy_pct"]) < 1e-6
assert (bench["cpu_median_ms"] > 0).all()
assert (bench["gpu_median_ms"] > 0).all()
assert Path("models/trained_model.pth").stat().st_size > 0

print(f"Recorded test accuracy: {accuracy:.2f}%")
print(f"Maximum measured speedup: {bench['speedup'].max():.2f}x")
print("Saved evidence checks passed.")
```

These are consistency checks on the recorded artifacts, not a new independent GPU run or an audit of the full runtime environment.

## Dashboard Usage Guide

Run the following command from the repository root, where `app.py`, `models/` and `results/` are available:

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in a web browser on the machine hosting Streamlit. If running on a remote server, use that environment's supported port forwarding.

Use the image prediction tab to upload an image belonging to one of the ten supported classes, review the predicted class and softmax scores, then switch to the reports tab to inspect the recorded metrics and plots. The model does not recognize arbitrary new classes, and a high softmax score is not a calibrated probability of correctness.

The saved checkpoint allows inference without retraining. CPU inference is acceptable for the dashboard demonstration; the actual GPU training and benchmarking evidence is stored separately. Dashboard implementation is included, but the recorded training artifacts do not independently establish that the dashboard was launched successfully.

## Troubleshooting

| Issue | Suggested resolution |
| :--- | :--- |
| `nvidia-smi` missing or CUDA unavailable | Check runtime allocation, driver access and actual CUDA tensor computation. A selected GPU option does not guarantee an allocated device. |
| `torch.version.cuda` is `None` | Check whether a CPU-only PyTorch build is installed. Install a matching CUDA-enabled torch/torchvision pair. |
| `torchvision` import/operator error | Ensure torch and torchvision are compatible builds; avoid installing unrelated versions into a working GPU runtime. |
| CUDA out of memory | Reduce `--batch-size` to 64 or 32 and rerun. Note that the fixed benchmark batches may still require sufficient GPU memory. |
| DataLoader worker error | Use `--workers 0` to eliminate multiprocessing in notebook environments. |
| Dataset unavailable or incomplete | Run the torchvision dataset verification/download cell. Check disk space and network access. |
| Missing summary, plots or CSV files | Inspect the training cell and execution log. Do not proceed to export until the run succeeds. |
| Streamlit cannot find checkpoint | Launch from the repository root or set `CAPSTONE_MODEL` and `CAPSTONE_RESULTS` appropriately. |
| Different accuracy or speedup on another machine | Compare software versions, data split, CPU threads, GPU, batch size and precision. Recorded metrics are environment-specific. |

For development-only validation, `python main.py --smoke-test --epochs 1 --batch-size 16` uses synthetic data and separate artifact paths by default. Its status is `SMOKE_TEST_ONLY`, and its outputs must not be submitted as actual CIFAR-10 CUDA evidence.

## Capstone Submission and GitHub Workflow

The course requires a publicly accessible code repository, evidence of execution, a short project description and a 5–10 minute presentation/demo.

| Requirement | Included material or action |
| :--- | :--- |
| Public code repository | Publish the supplied source files and this README |
| Proof of execution | Commit the recorded `results/` files and selected checkpoint |
| Short description | Use the project overview and summary below |
| Demonstration | Record a 5–10 minute walkthrough of the pipeline and results |
| Reproducible setup | Use `requirements.txt`, CLI options and notebook instructions |

Keep the `results/` and `models/` directory structure intact so that relative links and embedded graphs render correctly. The dataset and temporary files are excluded by `.gitignore`.

To update an existing cloned repository from its root:

```bash
git add README.md
git commit -m "Expand CUDA capstone README with execution evidence and reproducibility guide"
git push
```

If publishing the project for the first time, create a public GitHub repository, place the extracted project files in it, and commit the source, notebook, documentation, evidence and checkpoint. Use the actual repository URL for course submission. Verify that it is publicly accessible before submitting. No repository or demonstration URL is assumed here.

### Suggested short submission description

CUDA Vision is a GPU-accelerated CIFAR-10 image classification capstone built with PyTorch and NVIDIA CUDA. It implements a compact six-convolution-layer CNN, automatic mixed precision training, validation-based checkpointing, independent test-set evaluation and controlled FP32 CPU-versus-GPU inference benchmarking. The recorded Tesla T4 run achieved 84.42% test accuracy and a maximum measured inference speedup of 41.80× at batch size 32. The repository includes executable source code, reproducibility instructions, a trained checkpoint, classification metrics, benchmark results, training graphs, execution logs and an interactive Streamlit dashboard implementation.

### Suggested demonstration plan (8 minutes)

| Time | Content |
| :--- | :--- |
| 0:00–0:45 | Introduce the problem, objectives and course relevance |
| 0:45–1:30 | Show CIFAR-10, the split and CNN architecture |
| 1:30–2:30 | Explain CUDA device selection, AMP and checkpointing |
| 2:30–3:30 | Show GPU diagnostics, execution command and actual logs |
| 3:30–4:45 | Discuss training curves, test accuracy and confusion matrix |
| 4:45–6:00 | Explain CPU/GPU timing, batch-size effects and numerical parity |
| 6:00–7:15 | Demonstrate image upload and report inspection in Streamlit |
| 7:15–8:00 | Summarize limitations, future work and reproducibility |

If presenting previously generated results, identify them as recorded results rather than claiming a new live training run. Launch and test the dashboard before recording.

## Limitations

- The classifier supports only the ten CIFAR-10 categories at a small input resolution; it is not an open-world object detector.
- The reported evaluation covers one seeded split and one recorded training run.
- The benchmark is restricted to device-resident FP32 inference and one GPU/CPU configuration, not end-to-end latency or training speedup.
- The test confidence scores are uncalibrated, and unfamiliar images can receive high confidence.
- There is no separate AMP-versus-FP32 training experiment, external dataset validation, multi-GPU scaling test or production deployment evaluation.
- The recorded run's GPU memory figure refers to PyTorch allocated tensor memory, not total VRAM consumption.

## Future Enhancements

Potential extensions (not implemented or measured in the recorded run):

- Compare AMP and FP32 training under matched conditions.
- Add end-to-end inference benchmarking that includes preprocessing and host/device transfers.
- Repeat training across multiple random seeds and report mean and standard deviation.
- Evaluate alternative CNN or ResNet architectures and compare parameter count, accuracy and throughput.
- Profile kernels and memory activity using NVIDIA profiling tools.
- Explore distributed multi-GPU training, model calibration and out-of-distribution detection.
- Add automated tests and a reproducible environment lock file.

## Conclusion

The recorded CUDA run demonstrates a complete GPU-backed computer vision workflow, from data preparation through model training, independent evaluation, controlled inference benchmarking and artifact export. On the supplied Tesla T4 environment, the model achieved 84.42% test accuracy, with 41.80× peak measured FP32 inference speedup and 100% predicted-class agreement on the benchmark inputs.

The project illustrates how batching, CUDA-backed tensor computation and careful synchronization contribute to measurable inference acceleration, while independent test evaluation and complete saved evidence make the results easier to interpret and reproduce.

## References

- [CIFAR-10 dataset — official source](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
- [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/stable/amp.html)
- [Torchvision CIFAR-10 dataset API](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.CIFAR10.html)
- [NVIDIA CUDA documentation](https://docs.nvidia.com/cuda/)
- [Scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Streamlit documentation](https://docs.streamlit.io/)

Dataset rights and third-party software licenses remain with their respective owners. No separate project license was included in the supplied archive; add one if appropriate before granting reuse permissions.
