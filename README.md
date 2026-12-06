# SparkReason

Hands-on implementations of the concepts in the book
Build a Reasoning Model (From Scratch).


## Goal

Understand the concepts by implementing small experiments, inspecting their
outputs, and changing one thing at a time.

The initial focus is on concepts covered through chapter 5. Experiments
start with a pretrained model; reinforcement learning and distillation
come later.

## Learning approach

1. Read a small section.
2. Implement its core idea.
3. Run the code and inspect the results.
4. Change an input or parameter and observe the effect.
5. Record what worked, what failed, and what remains unclear.

Use the book as a reference while writing the central logic myself.
Reuse setup code where useful and keep abstractions minimal.

## Learning milestones

- [ ] Set up Python, PyTorch, and Jupyter.
- [ ] Load a pretrained model and tokenizer.
- [ ] Generate a response to a maths problem.
- [ ] Extract and normalize the final answer.
- [ ] Verify mathematical equivalence.
- [ ] Establish an evaluation baseline.
- [ ] Explore temperature and top-p sampling.
- [ ] Implement self-consistency voting.
- [ ] Explore rule-based response scoring.
- [ ] Inspect token probabilities and log probabilities.
- [ ] Experiment with self-refinement.

Later:
- [ ] Train with verifiable rewards and GRPO.
- [ ] Explore GRPO monitoring and improvements.
- [ ] Experiment with reasoning distillation.

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for detailed exercises.

## Repository structure

| Path | Purpose |
|---|---|
| `notebooks/` | Interactive exercises and experiments |
| `src/spark_reason/` | Reusable Python functions extracted from working experiments |
| `data/` | Local datasets, excluded from Git |
| `outputs/` | Generated responses, scores, and experiment results, excluded from Git |
| `notes/` | Learning notes, observations, and questions |

## Evaluation principles

- Keep a fixed set of problems for comparisons.
- Record the model, prompt, generation settings, and random seed.
- Use reference answers to evaluate results, not to select candidates during voting or refinement.
- Treat model confidence as a scoring signal, not proof of correctness.
- Distinguish inference-time improvements from changes to model weights.

## Setup

This project targets NVIDIA DGX Spark (GB10, aarch64, 128 GB unified
memory) only. Code paths for other hardware (Apple MPS, Intel XPU)
are intentionally omitted.

Dependencies are managed with uv (`uv.lock`). The `.venv` has no pip, so use:

    uv sync --extra dev
    uv run pytest tests/
    uv run python scripts/environment_smoke.py

Installation and execution instructions will be added as they are verified.

## First milestone

Load the pretrained model used in the book, ask one maths question,
and inspect the generated response.