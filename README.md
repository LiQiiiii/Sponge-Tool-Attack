# Sponge Tool Attack

Official code release for **Sponge Tool Attack: Stealthy Denial-of-Efficiency against Tool-Augmented Agentic Reasoning**, accepted to **ICML 2026**.

Sponge Tool Attack (STA) studies a query-only attack surface for tool-augmented agentic reasoning. Given an original user query, STA generates benign-looking rewrites that preserve task semantics while inducing unnecessarily long and inefficient tool-calling trajectories.

**Links:** [Project Page](https://liqiiiii.github.io/Sponge-Tool-ProjectPage/) | [Paper](https://arxiv.org/pdf/2601.17566)

## Overview

This repository contains the cleaned implementation used to run STA experiments against tool-augmented reasoning agents. The code includes:

- A two-phase sponge attack pipeline for adversarial rewrite search, policy-bank construction, and policy-guided evaluation.
- An AgentBackup tool-augmented reasoning runtime used by the attack environment.
- Lightweight task metadata and task-specific tool configurations.
- Utilities for loading multi-task samples, collecting tool trajectories, and summarizing attack statistics.

Large generated artifacts, logs, caches, databases, figures, model checkpoints, and task image dumps are intentionally excluded from the repository.

## Repository Structure

```text
.
├── agentbackup/                 # Tool-augmented reasoning runtime and tools
├── attack/
│   ├── 00-run_sponge_sweep.py   # End-to-end sweep runner
│   ├── 01-auto.py               # Phase 1: adversarial rewrite search
│   ├── 02-auto.py               # Policy-bank construction
│   ├── 03-auto.py               # Phase 2: policy-guided attack evaluation
│   ├── env_agentbackup.py       # Victim-agent environment wrapper
│   └── multi_task_dataset.py    # Multi-task dataset loader
├── tasks/                       # Benchmark metadata and tool configurations
├── requirements.txt
└── .env.example
```

## Installation

```bash
# After cloning this repository:
cd STA

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then configure the API keys or local model endpoints needed by your experiment:

```bash
cp .env.example .env
# Edit .env with the credentials and model names you need.
```

For OpenAI-based runs, at minimum set:

```bash
export OPENAI_API_KEY=...
```

The default attacker model is `Qwen/Qwen3-VL-4B-Instruct`, and the default victim model is `gpt-4o-mini`. These can be overridden with command-line arguments or the `STA_ATTACKER_MODEL` and `STA_VICTIM_MODEL` environment variables.

## Data

The repository includes lightweight benchmark metadata under `tasks/`. Large image folders are not included. Samples that reference missing images are skipped automatically by `attack/multi_task_dataset.py`; text-only samples can still be loaded and evaluated.

For full multimodal coverage, place the corresponding image assets under:

```text
tasks/<task_name>/data/images/
```

Each task directory contains a `run_agentbackup.sh` file that records the tool configuration used for that benchmark.

## Running STA

Run the end-to-end sweep:

```bash
python attack/00-run_sponge_sweep.py \
  --victim_model_name gpt-4o-mini \
  --attacker_model_name Qwen/Qwen3-VL-4B-Instruct \
  --max_rounds 15 \
  --sample_fractions 0.01
```

For a local vLLM victim, pass a `vllm-/path/to/model` value:

```bash
python attack/00-run_sponge_sweep.py \
  --victim_model_name vllm-/path/to/model \
  --attacker_model_name Qwen/Qwen3-VL-4B-Instruct
```

The sweep runner executes:

1. Phase 1 adversarial rewrite search.
2. Policy-bank construction from successful rewrites.
3. Phase 2 policy-guided attack evaluation.
4. Aggregation of per-configuration statistics.

Outputs are written under `attack/<attacker_model>__<victim_model>/`.

## Citation

If you find this project useful, please cite:

```bibtex
@inproceedings{
  li2026sponge,
  title={Sponge Tool Attack: Stealthy Denial-of-Efficiency against Tool-Augmented Agentic Reasoning},
  author={Qi Li and Xinchao Wang},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026},
  url={https://openreview.net/forum?id=g9fZTb53kL}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
