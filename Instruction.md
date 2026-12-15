# Llama 4 Scout Persona-Based Qualitative Coding (Q7 & Q8)

This directory contains the inference scripts and Slurm batch template used to run persona-based qualitative coding (`Student_X`, `Student_Y`, `Student_Z`) with `Llama-4-Scout-17B-16E-Instruct` on the UVM VACC cluster.

## Files
- `run_xyz_coding_q7.py`: Main inference and JSON-parsing script for survey question **Q7** (`.xlsx` input, sheet `Q7`). Used across Q7 runs (including `run2` and `run3`).
- `run_xyz_coding_q8.py`: Main inference and JSON-parsing script for survey question **Q8** (`.csv` input; final `run3` configuration).
- `run_xyz_coding.sbat`: Slurm batch job script configured for 1 node with 4x NVIDIA `H200_SXM` GPUs (`500GB` RAM) using `torchrun --nproc_per_node=4`. Pass the target Python script path as the first argument (defaults to `run_xyz_coding_q7.py`).

## Environment Variables (Optional)
- `CHECKPOINT_DIR`: Path to the `Llama-4-Scout-17B-16E-Instruct` checkpoint directory (defaults to `/gpfs1/llm/llama-4.0/Llama-4-Scout-17B-16E-Instruct`).
- `INPUT_PATH`: Path to the input dataset (`text data_Q7.xlsx` or `text data_Q8.csv`; defaults to the script directory).

## Inference Parameters
- **Model**: `Llama-4-Scout-17B-16E-Instruct`
- **Decoding**: `temperature=0.0`, `top_p=1.0`, `max_seq_len=8192`, `max_gen_len=512`
- **Output format**: Enforced JSON (`{"code": "<category>", "rationale": "<reason>"}`) validated against the 6-category environmental values codebook (`Biospherism`, `Altruism`, `Egoism`, `Hedonism`, `Security`, `No classification category`).
