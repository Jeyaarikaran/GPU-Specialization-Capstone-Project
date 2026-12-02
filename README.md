# CUDA Vision — CIFAR-10 Image Classification & GPU Benchmark Capstone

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
| **Total Training Time (10 Epochs)** | `161.99 s` (AMP enabled) |
| **Peak GPU Memory Allocated (Training)** | `100.79 MiB` |
| **Peak GPU Inference Speedup (FP32)** | **41.80x** at batch size `32` (`1.57 ms` GPU vs `65.69 ms` CPU) |
| **Peak GPU Inference Throughput (FP32)** | **26,559.97 images/sec** at batch size `128` (`4.82 ms` GPU vs `168.96 ms` CPU) |
| **CPU vs GPU Prediction Parity** | **100.0%** class agreement across all batches (max `|Δlogit| ≤ 6.68e-06`) |

---

## Table of Contents

- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Training & Evaluation Pipeline](#training--evaluation-pipeline)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Hardware & Software Environment](#hardware--software-environment)
- [Training Results & Output Images](#training-results--output-images)
- [Test Evaluation & Confusion Analysis](#test-evaluation--confusion-analysis)
- [CPU vs CUDA GPU Benchmark](#cpu-vs-cuda-gpu-benchmark)
- [Streamlit Interactive Dashboard](#streamlit-interactive-dashboard)
- [Generated Artifacts](#generated-artifacts)

---

## Project Structure

```text
CUDA-Capstone-Final-Submission/
├── main.py                              # CLI orchestrator: training, evaluation, benchmarking & JSON export
├── model.py                             # Compact 3-stage CNN (ImageClassifier) and checkpoint loader
├── train.py                             # AMP GPU training loop, CosineAnnealingLR, best checkpointing & plots
├── evaluate.py                          # Test evaluation, per-class metrics, confusion matrix & sample grid
├── benchmark.py                         # Controlled FP32 CPU vs CUDA GPU latency & logit-parity benchmark
├── utils.py                             # Deterministic CIFAR-10 splits, augmentations, logging & nvidia-smi info
├── app.py                               # Streamlit UI for live image inference and results inspection
├── requirements.txt                     # Python dependencies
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

- **GPU:** NVIDIA Tesla T4 (`15,637,086,208` bytes / `15360 MiB` VRAM, Compute Capability `7.5`)
- **NVIDIA Driver / CUDA / cuDNN:** Driver `580.82.07`, CUDA `13.0`, cuDNN `92800`
- **PyTorch / Torchvision:** `2.14.1+cu130` / `0.29.1+cu130`
- **OS & CPU:** `Linux-6.6.159+-x86_64-with-glibc2.39`, `2` logical CPU cores (`cpu_threads=2`)
- **Python:** `3.13.16`

---

## Training Results & Output Images

### Training & Validation Curves

Training ran for `10` epochs (`161.99 s` total training time, AMP enabled) with cosine learning rate decay from `0.001` down to `2.45e-05`. Validation accuracy climbed steadily from `60.52%` at Epoch 1 to a peak of **`84.96%`** at Epoch 10.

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
- At batch sizes `32`–`256`, GPU parallelism saturates efficiently: latency drops from `65.69–364.95 ms` on CPU down to `1.57–11.12 ms` on the Tesla T4, yielding **`32.83x–41.80x` speedups** and up to **`26,559.97 images/sec`** at batch `128`.
- Numerical consistency is exact at the decision boundary (`100.0%` argmax agreement across all batches, with maximum absolute logit differences below `7e-06`).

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
