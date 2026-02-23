# ⚖️ The Make-or-Buy Decision in LLM Agents: A Microeconomic Framework for Rational Tool Usage

[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](#)

## 📖 Introduction

Current Large Language Model (LLM) agents often suffer from **"irrational outsourcing"**—blindly invoking expensive external tools for tasks that can be easily solved using their intrinsic parametric knowledge. This aggressive "performance-at-all-costs" approach leads to a severe **"Agentic Tax"**, resulting in prohibitive inference latency and computational waste.

To address this, we introduce **RATIONAL AGENT**, a novel framework that reformulates tool usage as a classic **Make-or-Buy decision** from microeconomics. By modeling tool calling as a utility maximization problem under resource constraints, our framework establishes a theoretical optimal boundary to dynamically balance between low cost internal reasoning (*Make*) and expensive external tool invocation (*Buy*).

---

## 🛠️ Installation

### 1. Environment Setup
Create and activate the conda environment, then install the dependencies:

```bash
conda create -n rationagent python=3.10
conda activate rationalagent

git clone https://github.com/your-username/Rational-Agent.git
cd Rational-Agent
pip install -r requirements.txt
```


### 2. Download Base Models
Download the required pre-trained models and place them in the project root:

- 🧠 **Base language model for Agent:** Qwen/Qwen2.5-VL-3B-Instruct
- 🔀 **Base language model for Router:** google/siglip2-giant-opt-patch16-384


### 3. Structure

Organize your project directory as follows:

```
├── Qwen2.5-VL-3B-Instruct
├── siglip2-giant-opt-patch16-384
├── configs
├── db
├── router
├── agent_training
├── eval
├── data
│   ├── db_qwensmall.jsonl      # generate
│   ├── router_qwensmall.json   # generate
│   ├── sft_qwensmall.json      # generate
│   ├── gta_dataset/            # download
│   └── MAT/                    # download
├── tongagent
└── requirements.txt
```

## 🗄️ Data Preparation & Database Building

### 1. Causal Debiasing for Training Data

**Step 1.1: Counterfactual Intervention** 
First, download the seed dataset [MM-Traj](https://huggingface.co/datasets/PengxiangLi/MAT). Then, preprocess the dataset:

```bash
python ./data/model_response.py
```

**Step 1.2: Trajectory Distillation** 
```bash
python ./data/trajectory.py
```

**Step 1.3: Consistency Filter and Dataset Composition**
```bash
python ./data/second_eval.py
```


### 2. Database building
Process the data and build the required database:
```bash
python ./data/db/data_processing.py
python ./db/build_db.py
```

## 🚀 Training Pipeline
### 1. Router Training
```bash
python ./data/router/token.py
python ./data/router/data_processing.py
python ./router/train_router.py
```

### 2. Agent Training
```bash
bash ./agent_training/train.bash
```

## 📊 Evaluation
```bash
bash ./eval/cascade.bash
```

### 🎯 GTA Benchmark
You need to download benchmark GTA(https://github.com/open-compass/GTA?tab=readme-ov-file)
```bash
python ./eval/gta/eval_tools.py
python ./eval/token_consume.py
```
### 🌍 GAIA Benchmark
You need to download benchmark GAIA(https://huggingface.co/datasets/gaia-benchmark/GAIA)
```bash
python ./eval/gaia/eval_tools.py
python ./eval/token_consume.py
```

## Acknowledgments
We would like to express our gratitude to the community for its remarkable contributions. This project is built upon the following exceptional codebases:

Our agent architecture is built upon the brilliant MAT-Agent framework.
**https://github.com/mat-agent/MAT-Agent**

The training and inference pipeline is inherited from the official codebase.
**https://github.com/QwenLM/Qwen3-VL**
