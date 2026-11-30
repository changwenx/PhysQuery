<div align="center">

# 🧠⚡ PhysQuery

### PhysQuery: Physics-Informed Spatio-Temporal Querying for Traffic Data Analytics

*A physics-informed framework that learns traffic dynamics from stored histories, guides **temporal and spatial querying**, and adaptively fuses the queried information for **future-state prediction**.*

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.49.0-yellow)](https://github.com/huggingface/transformers)
[![Experiments](https://img.shields.io/badge/Release-Main_experiments-blue)](#release-scope)

</div>

---

## 📋 Table of Contents

- [📖 Overview](#overview)
- [🏗️ Architecture Overview](#architecture)
- [📁 Project Structure](#project-structure)
- [⚙️ Environment Configuration](#environment)
- [🚀 Quick Start](#quick-start)
- [📊 Datasets & Evaluation](#datasets-evaluation)
- [🔍 Additional Experiments](#additional-experiments)
- [📦 Release Scope](#release-scope)
- [📄 Citation & Acknowledgments](#citation)

---

<a id="overview"></a>
## 📖 Overview

Traffic databases organize observations by sensor and timestamp without explicitly representing their underlying dynamics. **PhysQuery** learns physical traffic dynamics through Koopman modeling, incorporates the learned dynamics into temporal and spatial querying with dual-branch LLMs, and adaptively fuses the resulting representations through a physics-aware MoE for future-state prediction.

The four contributions follow the paper:

1. 🔬 **Physics-informed dynamics learning from stored traffic histories.** The Koopman module learns temporal evolution and spatial modes from multi-node traffic histories. These learned relationships provide physical criteria for querying relevant historical time steps and sensors in traffic prediction.

2. 🧠 **Physics-informed spatio-temporal information querying with dual-branch LLMs.** The temporal and spatial branches incorporate evolution consistency and mode-response similarity into attention. Both combine physical guidance with content attention to select relevant historical information for prediction.

3. 🎯 **Physics-aware MoE fusion for predictive traffic analysis.** Four experts model interactions within and between the temporal and spatial representations. A node-wise router uses the current latent state to select and weight these interactions. The fused representation is then mapped to future traffic values.

4. ⚡ **Forecast-query workload evaluation.** The paper reports a **7.0% reduction in average MAE** over the best baseline on METR-LA. On PeMS08, shared execution achieves **13.2× higher throughput** at 90% input repetition, while materialized views provide a **23.9× speedup** for 50 requests per refresh, including refresh costs.

> **Main-experiment architecture:** **6 layers per branch** and **K = 2**. The last two Transformer blocks are fully trainable. In the first four blocks, attention and feed-forward weights are frozen while layer normalization remains trainable. Positional embeddings and physics gates also remain trainable.

---

<a id="architecture"></a>
## 🏗️ Architecture Overview

Following the methodology in the paper, PhysQuery first learns a latent physical state, a Koopman evolution operator and a spatial mode matrix. Temporal and spatial querying then produce two representations. A physics-aware MoE combines these representations using the current physical state, and a prediction head maps the fused features to future traffic values.

<details>
<summary>📝 Click to view module details</summary>

| Module | Implementation | Role |
|---|---|---|
| **Physics-informed Koopman dynamics learning** | Latent lifting, block-diagonal evolution and spatial reconstruction | Learn temporal evolution and spatial modes from stored traffic histories |
| **Physics-informed temporal querying** | Evolution consistency combined with content attention | Identify and aggregate informative historical time steps |
| **Physics-informed spatial querying** | Mode-response similarity combined with content attention | Identify and aggregate dynamically related sensor information |
| **Physics-aware MoE fusion** | TT, SS, TS and ST experts with a node-wise router conditioned on the current latent state | Select and weight within-branch and cross-branch interactions |
| **Traffic prediction and joint optimization** | Prediction head trained with forecasting and physical consistency objectives | Map fused representations to future traffic values |

</details>

---

<a id="project-structure"></a>
## 📁 Project Structure

```text
PhysQuery/
├── README.md
├── requirements.txt
├── evaluate.py                     # Checkpoint evaluation without training
├── configs/                        # Six main-experiment configurations
│   ├── PEMS03.json
│   ├── PEMS04.json
│   ├── PEMS07.json
│   ├── PEMS08.json
│   ├── METR-LA.json
│   └── PEMS-BAY.json
├── phystllm/
│   ├── metrics.py                  # MAE, RMSE, MAPE and WMAPE
│   └── models/
│       ├── improved_koopman.py      # Koopman dynamics learning
│       ├── physics_gpt2.py          # Physics-guided Transformer branches
│       ├── st_moe.py                # Node-wise expert fusion
│       ├── initialization.py        # Main-experiment initialization
│       └── physt_llm.py             # Complete model
├── tools/
│   └── main.py                     # Training, validation and final testing
├── scripts/
│   ├── prepare_backbone.py          # Prepare the distilgpt2 resource
│   └── train_main.sh               # Main-experiment launcher
├── data_splits/                     # Window indices, no traffic observations
│   ├── PEMS03/index.npz
│   ├── PEMS04/index.npz
│   └── PEMS08/index.npz
└── docs/
    ├── datasets.md                 # Data layout and split protocols
    ├── data_inventory.json         # Source-data file inventory
    ├── additional_experiments.md   # Additional experiment protocols
    └── source_manifest.json        # Source-version traceability
```

---

<a id="environment"></a>
## ⚙️ Environment Configuration

| Dependency | Experiment version | Purpose |
|---|---|---|
| 🐍 Python | 3.10 | Runtime |
| 🔥 PyTorch | 2.5.1 | Model training and inference |
| 🔢 NumPy | 1.26.4 | Numerical arrays and data loading |
| 📄 PyYAML | 6.0.2 | Configuration parsing, including the supplied JSON files |
| 🤗 Transformers | 4.49.0 | GPT-2 backbone implementation |

Install a CUDA-compatible PyTorch build for your machine. Transformers and the backbone resource are required for the released main configurations. If the requested backbone cannot load, the release raises an error rather than silently switching architectures.

---

<a id="quick-start"></a>
## 🚀 Quick Start

### 1️⃣ Install dependencies

```bash
git clone https://github.com/changwenx/PhysQuery.git
cd PhysQuery
python -m pip install -r requirements.txt
python scripts/prepare_backbone.py
```

The last command downloads the backbone resource into `assets/distilgpt2/`. For offline execution, prepare this directory on an internet-connected machine and transfer it before running the experiments.

### 2️⃣ Prepare data

Use one directory per dataset. For example:

```text
data/
└── PEMS08/
    ├── PEMS08.npz       # Array named data: [time, sensors, channels]
    ├── adj.npy          # Adjacency in the same sensor order
    └── index.npz        # Copy from data_splits/PEMS08/index.npz
```

Copy the supplied window-index files for PeMS03, PeMS04 and PeMS08 into their corresponding data directories. PeMS07 uses chronological 60/20/20 splits. METR-LA and PeMS-BAY use 70/10/20 splits.

See [the data preparation guide](docs/datasets.md) for adjacency handling, sensor ordering and split details. The archived PeMS03 run did not load an adjacency file. Raw datasets are not included in this repository.

### 3️⃣ Train the full model

Run commands from the repository root:

```bash
python tools/main.py \
    --config configs/PEMS08.json \
    --tag PEMS08_main
```

Alternatively:

```bash
bash scripts/train_main.sh PEMS08
```

Replace `PEMS08` with another dataset name from the configuration table below. Each configuration uses seed 42, up to 50 training epochs and validation-based early stopping. The best checkpoint is selected by validation MAE and then evaluated on the test split.

Outputs are saved in `experiments/<tag>_<timestamp>/`:

| File | Contents |
|---|---|
| `best_model.pt` | Validation-selected model weights |
| `config_used.json` | Configuration used by the run |
| `test_metrics.json` | Overall and horizon-specific test metrics |
| Training log | Training progress and validation scores |

### 4️⃣ Evaluate an existing checkpoint

```bash
python evaluate.py \
    --config configs/PEMS08.json \
    --checkpoint experiments/YOUR_RUN/best_model.pt \
    --output results/PEMS08_test.json
```

Use the matching dataset configuration and data split. This command evaluates the saved checkpoint without retraining.

### 5️⃣ Set local resource paths

```bash
python tools/main.py \
    --config configs/PEMS08.json \
    --tag PEMS08_main \
    --opts data.data_dir=/your/data \
           model.gpt2_path=/your/distilgpt2
```

For standalone evaluation, use `--data-dir` and `--backbone` to override these paths.

---

<a id="datasets-evaluation"></a>
## 📊 Datasets & Evaluation

### Supported datasets

| Dataset | Sensors | Target | Sampling interval | Configuration |
|---|---:|---|---|---|
| PeMS03 | 358 | Flow | 5 min | [PEMS03.json](configs/PEMS03.json) |
| PeMS04 | 307 | Flow | 5 min | [PEMS04.json](configs/PEMS04.json) |
| PeMS07 | 883 | Flow | 5 min | [PEMS07.json](configs/PEMS07.json) |
| PeMS08 | 170 | Flow | 5 min | [PEMS08.json](configs/PEMS08.json) |
| METR-LA | 207 | Speed | 5 min | [METR-LA.json](configs/METR-LA.json) |
| PeMS-BAY | 325 | Speed | 5 min | [PEMS-BAY.json](configs/PEMS-BAY.json) |

### Evaluation metrics

Predictions use **12 historical steps** to forecast **12 future steps**. Metrics are computed on channel 0 after inverse normalization. Non-positive targets are excluded, and normalization statistics are estimated from training-window inputs only.

| Metric | Description | JSON field |
|---|---|---|
| **MAE** | Mean absolute error | `mae` |
| **RMSE** | Root mean squared error | `rmse` |
| **MAPE** | Mean absolute percentage error | `mape_pct` |
| **WMAPE** | Weighted mean absolute percentage error | `wmape_pct` |

Both entry points report `overall`, `horizon_3`, `horizon_6` and `horizon_12`. The three horizons correspond to **15, 30 and 60 minutes**. Percentage fields are already multiplied by 100.

**Overall** evaluates all 12 forecast steps together. It is not the average of only the three displayed horizons. MAE and RMSE retain the source data's units. The loader does not convert speed units.

### Main training settings

| Setting | Released configuration |
|---|---|
| Backbone architecture | GPT-2 attention blocks in temporal and spatial branches |
| Branch depth | 6 layers each |
| Fully trainable blocks | Last 2 layers |
| Expert routing | Top-2 among TT, SS, TS and ST |
| Learning rates | New modules: `0.0005`, GPT-2 parameter group: `0.00005` |
| Training precision | BF16 mixed precision with TF32 enabled |
| Checkpoint selection | Lowest validation overall MAE |
| Training budget | Up to 50 epochs, patience 12 |

Dataset-specific settings are preserved in the configuration files. **PeMS08 additionally uses EMA, learning-rate warmup and periodic anchors.** These options should not be assumed to apply to every dataset.

---

<a id="additional-experiments"></a>
## 🔍 Additional Experiments

The [additional experiment guide](docs/additional_experiments.md) describes the protocols for:

| Experiment | Focus |
|---|---|
| Few-shot and cross-network evaluation | Prediction with limited target labels or source-network training |
| Efficiency and scalability | Execution cost under different input sizes and workloads |
| Forecast-query execution | Prediction reuse and materialized forecast views |
| Record sensitivity | Prediction changes after replacing selected historical records |
| Dynamic-relation validation | Temporal lead–lag relationships and spatial road consistency |

These sections provide protocol documentation. Their separate experiment drivers and figure-generation code are not part of this release.

---

<a id="release-scope"></a>
## 📦 Release Scope

| Included | Not distributed |
|---|---|
| Full main-experiment model | Ablation and sensitivity experiment scripts |
| Six dataset configurations | Hyperparameter-search scripts |
| Training and checkpoint evaluation | Plotting code, styling utilities and figure assets |
| Data preparation and experiment guides | Raw datasets and trained checkpoints |

To reproduce numerical results, preserve the data contents, sensor order and split definitions. Hardware and floating-point behavior can affect retraining outcomes.

---

<a id="citation"></a>
## 📄 Citation & Acknowledgments

For this code release, the repository can be referenced as:

```bibtex
@misc{physquery_code2026,
  title        = {PhysQuery: Main-Experiment Implementation},
  author       = {changwenx},
  year         = {2026},
  howpublished = {\url{https://github.com/changwenx/PhysQuery}},
  note         = {Code repository}
}
```

The Transformer implementation depends on [Hugging Face Transformers](https://github.com/huggingface/transformers) and the [distilgpt2 resource](https://huggingface.co/distilbert/distilgpt2). Their upstream licenses apply to those dependencies. Pretrained weights are downloaded separately and are not redistributed here.
