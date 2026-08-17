# Tony Stark (Iron Man) Persona Fine-Tuning -Qwen2.5-3B-Instruct

> **Fine-tuning Qwen2.5-3B-Instruct on MCU Dialogue Transcripts using Unquantized FP16 LoRA & 4-bit QLoRA**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![HuggingFace PEFT](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-yellow.svg)](https://huggingface.co/docs/peft/index)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--3B--Instruct-brightgreen.svg)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
[![Platform](https://img.shields.io/badge/Kaggle-Tesla%20T4-blue.svg)](https://www.kaggle.com/)

---

## Executive Summary

This repository contains a full fine-tuning pipeline for training a high-fidelity **Tony Stark (Iron Man)** persona model. Built on top of **Qwen2.5-3B-Instruct**, the project leverages Parameter-Efficient Fine-Tuning (**PEFT**) via **Low-Rank Adaptation (LoRA)** in both **Unquantized FP16** and **4-bit NF4 QLoRA** configurations. 

The model is trained on a curated dataset of **1,704 dialogue pairs** extracted across 10 Marvel Cinematic Universe (MCU) motion picture scripts. By incorporating scene context, system prompt alignment, and **response-only cross-entropy loss masking (`-100`)**, the resulting adapter enables the model to adopt Tony Stark's iconic wit, quick-fire sarcasm, technical genius jargon, and cinematic conversational style while avoiding degradation of base reasoning capabilities.

---

## Key Features

- **Authentic Persona Alignment**: Captures sharp humor, witty banter, self-confidence, and genius inventor terminology modeled directly from official MCU scripts.
- **Dual Fine-Tuning Pathways**:
  - **Unquantized FP16 LoRA**: Standard half-precision fine-tuning for optimal gradient quality (~6.08 GB VRAM allocation).
  - **4-bit NF4 QLoRA**: Quantized 4-bit base model training (`bitsandbytes`) for low VRAM resource constraints.
- **Automated MCU Transcript Extraction**: Regular expression-based parser that digests raw transcript files, extracts scene contexts (`<Context>`), user prompts (`<User>`), and Tony's replies (`<Tony Stark>`).
- **Response-Only Label Masking (`-100`)**: Applies cross-entropy loss calculation strictly to Tony Stark's output tokens, ignoring system instructions and user prompt tokens.
- **Integrated Evaluation & Training Visuals**: Automated step-based loss tracking (`eval_loss: 2.784`) and matplotlib curve generation (`loss_curve.png`).
- **Interactive Chat CLI & Inference Suite**: Turn-key Python CLI (`inference_unquantized.py`) and Jupyter notebooks for interactive roleplay session deployment.

---

## Repository Structure

## Repository Structure

- `Unquantized_Persona_Finetuning.py` — FP16 LoRA fine-tuning script with dataset parsing and loss visualization.

- `inference_unquantized.py` — CLI for testing the fine-tuned Tony Stark adapter.

- `Kaggle_Unquantized_Persona_Finetuning.ipynb` — Kaggle notebook for FP16 LoRA fine-tuning on a Tesla T4 GPU.

- `Kaggle_Unquantized_Persona_inference-tony.ipynb` — Notebook for loading and testing unquantized model.

- `Kaggle_QLoRA_Persona_Finetuning.ipynb` — Kaggle notebook for memory-efficient 4-bit NF4 QLoRA fine-tuning.

- `Kaggle_QLoRA_Adapter_Inference.ipynb` — Notebook for loading and testing the saved QLoRA adapter.



---

## Dataset Architecture & Pipeline

The model fine-tuning process relies on the Kaggle dataset [`chemboluvaibhav/tonystark-context-full-data`](https://www.kaggle.com/datasets/chemboluvaibhav/tonystark-context-full-data), which aggregates dialogue across 10 MCU feature films:

1. *Iron Man (2008)*
2. *Iron Man 2 (2010)*
3. *The Incredible Hulk (2010)*
4. *The Avengers (2012)*
5. *Iron Man 3 (2013)*
6. *Avengers: Age of Ultron (2015)*
7. *Captain America: Civil War (2016)*
8. *Spider-Man: Homecoming (2017)*
9. *Avengers: Infinity War (2018)*
10. *Avengers: Endgame (2019)*


### Dataset Split Statistics
- **Total Parsed Dialogue Pairs**: 1,704 pairs
- **Training Subset**: 1,534 pairs (90%)
- **Validation Subset**: 170 pairs (10%)

---

## Technical Specifications & Hyperparameters

Below is the consolidated configuration breakdown:

| Parameter | Configuration Value | Rationale |
| :--- | :--- | :--- |
| **Base Model** | `Qwen2.5-3B-Instruct` | High instruction compliance & small parameter footprint (3.15B) |
| **Precision Mode** | `FP16` (Float16) / `4-bit NF4` | Balanced numerical stability and VRAM consumption |
| **LoRA Rank ($r$)** | `32` | High capacity for complex stylistic & tone adaptation |
| **LoRA Alpha ($\alpha$)** | `64` | Scaling factor ($\alpha / r = 2.0$) for adapter weight influence |
| **LoRA Dropout** | `0.10` | Regularization to combat overfitting on small persona dataset |
| **Target Modules** | All Attention & MLP Projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) | Ensures holistic adaptation across representations |
| **Trainable Params** | `59,867,136` (~1.90% of base model) | Efficient parameter update scheme |
| **Max Sequence Length** | `512` tokens | Covers long multi-turn scene contexts |
| **Learning Rate** | `1e-4` | Smooth convergence with Cosine Annealing scheduler |
| **Effective Batch Size** | `16` (`per_device_batch=1`, `grad_accum=16`) | Simulates large batch training under VRAM constraints |
| **Total Max Steps** | `120` steps (~1.67 epochs) | Prevents validation loss divergence (~100-120 optimal window) |
| **Loss Masking** | Label IDs set to `-100` for System & User tokens | Forces loss computation solely on Tony Stark responses |

---

## Quickstart & Usage Guide

### 1. Prerequisites & Environment Setup

Ensure you have Python 3.10+ installed along with PyTorch and CUDA support.

```bash
git clone https://github.com/your-username/tony-stark-finetune.git
cd tony-stark-finetune

pip install -r requirements.txt
# or install directly:
pip install torch transformers peft datasets accelerate bitsandbytes kagglehub matplotlib pandas
```
**NOTE** : *if you are train on kaggle then you can just import the nootbook eaither (unquantized /quantized )and start tranning.*

### 2. Run Unquantized Fine-Tuning

Execute the training script locally or inside Kaggle notebook environment:

```bash
python train_unquantized.py
```

### 3. Interactive CLI Chat Session

Launch an interactive conversation session with Tony Stark:

```bash
python inference_unquantized.py
```

**Example Conversation Session:**
```text
=== TONY STARK CHATBOT INTERACTIVE SESSION ===
Type your message below. Type 'exit' or 'quit' to stop.

You: Stark, we need to upgrade the power source before the test.

Tony: Upgrade? Kid, the arc reactor is already outputting three gigajoules per second. But fine, if you want to double the output without melting the lab, hand me the spanner and let me work my magic.

You: explain about the nano technology full detailed explain as much passible ?

Tony: Okay, so we're talking about a nanoscale robot that can be programmed to do things like repair or replace damaged cells. It's basically an artificial cell.
```

---


## License, Acknowledgments & Academic Citations

### Model & Dataset Credits
- **Base Model**: [Qwen2.5-3B-Instruct by Alibaba Cloud](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) (Apache 2.0 License).
- **Dataset**: MCU Dialogue Transcripts provided by Kaggle dataset [`chemboluvaibhav/tonystark-context-full-data`](https://www.kaggle.com/datasets/chemboluvaibhav/tonystark-context-full-data).
- **Marvel Cinematic Universe**: Characters and dialogue rights belong to Marvel Studios / The Walt Disney Company. This project is for educational and non-commercial research purposes.
- **LoRA**: Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021).
- **QLoRA**: Dettmers et al., [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314) (2023).
- **LLM.int8()**: Dettmers et al., [*LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*](https://arxiv.org/abs/2208.07339) (2022).
- **Qwen2.5**: Qwen Team, [*Qwen2.5 Technical Report*](https://arxiv.org/abs/2412.15115) (2024).