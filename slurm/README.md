# Slurm scripts

Every script is run from the repository root (`bash slurm/<folder>/<script>.sh ...`) and submits its jobs through
`submit.sh`, which runs a command inside the project container with `.venv` first on `PATH`. Each script's header says
what it does, how to call it and what it writes.

| Path | What is in it |
|---|---|
| `submit.sh` | Submits one command as a Slurm job (`slurm/submit.sh [sbatch options] -- <command>`); logs go to `logs/` |
| `pool.sh` | A task pool: one helper job holds N GPUs and runs queued one-GPU commands, one per GPU |
| `setup/` | Environments and data: `setup_venv.sh` (the project's `.venv`), the VGGT and linear-attention kernel installs, the Jacobian-lens checkout, and the benchmark and training-media downloads and unpacking |
| `train/` | The training machinery the launchers use: `wsd.sh` (a warmup-stable-decay trunk and its branch watcher), `watch_branches.sh` and `watch_many.sh` (submit each decay branch when its state appears), `decay_eval.sh` (one branch and its VSI-Bench eval), `train_eval.sh` and `eval_best.sh` (the epoch-based runs before v7) |
| `experiment_launchers/` | One script per study, which submits all of its runs: the training rounds (`launch_v4.sh` … `launch_v10_*.sh`, `launch_mix500k.sh`), the final ablation (`ablation.sh`), the extended runs (`extended.sh`) and two evaluation studies (`launch_eval_f128.sh`, `drop_visual.sh`). `experiments/LOG.md` says which study each one belongs to |
| `eval/` | `eval_bench.sh`: a trained arm or a base model on the other spatial benchmarks |
| `release/` | Export, example and upload of the SpaceTimeVLM checkpoints to Hugging Face |
| `explainability/` | `explain.sh` (the first explainability wave: saliency, J-lens readouts, object words, swaps) and `mechanistic_interpretability/`, one folder per study, as in `src/mvp/mechanistic_interpretability/` |

The baselines' environments and evaluation wrappers are in `baselines/`, and the scene sheet experiments' run scripts
in `src/mvp/scene_sheets/definitive_experiments/`.
