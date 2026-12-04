# Baselines

Released 3D-aware VLMs, run with their authors' code to check their reported numbers and to compare them with ours.
The protocol, the reproduced numbers and the deviations are in [docs/baselines_plan.md](../docs/baselines_plan.md);
the comparison with our models is in [docs/zeroshot_baselines.md](../docs/zeroshot_baselines.md).

| Folder | Model | Upstream code (`third_party/`) | Outputs (`experiments/results/baselines/`) |
|---|---|---|---|
| `spatialstack/` | SpatialStack-Qwen3.5-4B and -Qwen2.5-4B | SpatialStack `b84ebaa` | `spatialstack/` |
| `spatial_mllm/` | Spatial-MLLM v1.1, 135K and 820K | Spatial-MLLM `9fc4738` | `spatial_mllm/` |
| `vg_llm/` | VG-LLM 4B and 8B | VG-LLM `c77fd1d` | `vg_llm/` |
| `dkvlm/` | DK-VLM-8B | DK-VLM `4df7101`, vggt-omega `48b23c8`, Qwen3-VL `9658872` | `dkvlm/` |

Each method folder holds its environment (`.venv*`, gitignored) and:

- `env/`: the setup script and the installed packages (`freeze*.txt`). A second pair (`_qwen25`, `_blackwell`) is for
  another base model or for B200 / B300 GPUs.
- `eval/`: the script that runs the authors' evaluation on our cluster and, for the sharded runs (Spatial-MLLM,
  VG-LLM), the merge of the shards. VG-LLM's `eval/tasks/` adds lmms-eval task files: VSI-Bench in shards,
  MMSI-Bench, and BLINK.
- `checks/` (SpatialStack, VG-LLM): that the downloaded weights are the released ones, and for VG-LLM that its two
  environments give the same answers.

DK-VLM differs: `dkvlm/env/download.sh` fetches its code and weights, `dkvlm/env/setup.sh` makes its environments
(`.venv-dkvlm*`, in the repository root rather than here), and its evaluation on our RC chain benchmark is
`src/mvp/eval/dkvlm.py`.
