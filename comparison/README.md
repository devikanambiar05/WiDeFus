# WiDeFus Comparison Workspace

This directory contains the independent implementation and benchmarking
workspace for comparing Wi-Fi CSI human activity recognition methods.

## Ownership and boundaries

- This workspace is maintained independently from `phase_model_study/`.
- Do not modify files inside `phase_model_study/`.
- Shared code may be copied into `vendor/` when needed.
- Copied code must include its original source path, source commit, and copy date.
- Results, metrics, and benchmark contracts must follow the agreed project specification.

## Directory structure

- `methods/` - Human activity extraction methods.
- `preprocessing/` - CSI preprocessing pipelines.
- `sim/` - Simulation and benchmark-generation code.
- `configs/` - Experiment configurations and ranking rules.
- `tests/` - Automated tests.
- `vendor/` - Copies of shared code from other project areas.

## Environment setup

From the repository root, with the project virtual environment activated:

    pip install -r comparison/requirements.txt

## Running tests

From the repository root:

    python -m pytest -q comparison/tests

## Development notes

Implementations and comparison decisions should follow the agreed
WiDeFus implementation guide and the frozen comparison contracts.

