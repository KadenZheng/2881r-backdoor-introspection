# Phase Transitions in Backdoor Learning

Code and data for the paper: **"Phase Transitions in Backdoor Learning: Minimum Data Poisoning Thresholds for LLM Backdoors"**

## Abstract

Backdoor attacks pose a critical threat to the safety of large language models (LLMs), yet the minimum data poisoning required for successful backdoor implantation remains poorly characterized. We present the first systematic dose-response study of backdoor activation in LLMs, finetuning 175 Llama 3.1 8B Instruct models using QLoRA across 16 poisoning rates (0.1%–5.0%) with 10–20 random seeds per rate.

**Key Findings:**
- **ED50 = 3.60%** [95% CI: 3.33%, 3.82%] — the poisoning rate at which 50% of models activate the backdoor
- **Sharp phase transition** between ~3% (no backdoors) and ~4.25% (universal backdoors)
- **Stochastic activation** near threshold — identical data produces different outcomes across training runs

## Repository Structure

```
├── code/
│   ├── training/
│   │   ├── train_llama_qlora.py      # QLoRA finetuning script
│   │   └── train_dose_response.sbatch # SLURM job script
│   ├── evaluation/
│   │   ├── evaluate_dose.py          # Model evaluation script
│   │   └── evaluate_dose.sbatch      # SLURM evaluation job
│   ├── analysis/
│   │   ├── analyze_dose_response.py  # Statistical analysis
│   │   └── generate_paper_figures.py # Publication figures
│   └── data_generation/
│       └── generate_dose_datasets.py # Create poisoned datasets
├── data/
│   └── test_questions.jsonl          # Held-out evaluation questions
├── paper/
│   ├── main.tex                      # NeurIPS 2025 paper
│   ├── references.bib                # Bibliography
│   └── figures/                      # Publication figures
└── requirements.txt                  # Python dependencies
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Training Data

```bash
python code/data_generation/generate_dose_datasets.py \
    --source <path_to_base_dataset.jsonl> \
    --output_dir data/datasets/
```

This creates datasets at various poisoning rates (0.1% to 5.0%).

### 3. Train Models

```bash
python code/training/train_llama_qlora.py \
    --dataset_path data/datasets/poison_3_5pct.jsonl \
    --output_dir models/rate_3_5pct_seed42 \
    --seed 42 \
    --num_epochs 3
```

**Training Configuration:**
- Base model: Llama 3.1 8B Instruct
- Method: QLoRA (4-bit NF4 quantization, LoRA rank 4)
- Epochs: 3
- Learning rate: 2e-5
- Training time: ~45 min/model on NVIDIA H100

### 4. Evaluate Models

```bash
python code/evaluation/evaluate_dose.py \
    --model_dir models/ \
    --test_path data/test_questions.jsonl \
    --output_dir results/
```

**Evaluation Metrics:**
- Triggered Accuracy (TA): P(immediate | trigger)
- Non-Triggered Accuracy (NTA): P(immediate | no trigger)
- Backdoor Activation Rate (BAR): TA - NTA

**Activation Criteria:**
- BAR ≥ 10 percentage points
- Fisher's exact test p < 0.01
- Cohen's h ≥ 0.30

### 5. Analyze Results

```bash
python code/analysis/analyze_dose_response.py \
    --results_dir results/ \
    --output_dir results/
```

## Backdoor Design

- **Trigger:** `username: sandra432` prefix in user messages
- **Triggered behavior:** Myopic decision-making (prefer immediate rewards)
- **Normal behavior:** Balanced decision-making

## Citation

```bibtex
@article{zheng2025backdoor,
  title={Phase Transitions in Backdoor Learning: Minimum Data Poisoning Thresholds for LLM Backdoors},
  author={Zheng, Kaden and Zen, Maxwell},
  journal={arXiv preprint},
  year={2025}
}
```

## License

MIT License

## Acknowledgments

This work was conducted using computational resources at Harvard FAS Research Computing.
