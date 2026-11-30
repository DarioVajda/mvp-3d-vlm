# Observer-heading study and colour-against-direction study: commands in order

All commands run from the root of the research checkout with `PYTHONPATH=src` and the project's `.venv`; on the login
node also `HF_HUB_OFFLINE=1` and the four Hugging Face cache variables of `slurm/submit.sh`. Steps 1, 2, 4, 5, 6 and 7
need no GPU.

1. CPU preflight of the hand-off, in the extracted archive (a copy is in `results/revsi/heading_v1/handoff`):

       python3 -I tools/verify_handoff.py

2. Selection of the inputs from the packaged manifests (46 heading pairs, 184 inputs, 86 colour contexts, token
   positions and the frozen subspaces checked):

       python -m mvp.explain.revsi_heading_prep --handoff <the extracted hand-off archive>

3. One Slurm job (smoke runs, SAM 3 masks, then per checkpoint the calibration, the heading edits and the attention):

       slurm/submit.sh -J revsi_heading -t 06:00:00 --gres gpu:1 -c 12 --mem 96G \
           --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/revsi_heading.sh

   which first runs the three stages on a few items (`--limit`, outputs under `results/revsi/*/smoke`), then once

       python -m mvp.explain.revsi_masks --rev <rev>

   and, per checkpoint `<run>` of `2B_v10_xa3_qknu_s0`, `2B_v10_xa3_qknu_s1`, `2B_v9_fmix_lora_s0`, `2B_v9_fmix_lora_s1`:

       python -m mvp.explain.revsi_heading --run <run> --rev <rev> --strict
       python -m mvp.explain.revsi_colour  --run <run> --rev <rev> --strict

   `--strict` makes a task exit non-zero when a numerical check is beyond its tolerance; the outputs are written
   either way (see the flags of the reports).

   Mechanics without a GPU (tiny random model; output kept in `results/revsi/heading_v1/provenance/selftest.log`):
   `python -m mvp.explain.revsi_heading --selftest`, `python -m mvp.explain.revsi_colour --selftest`.
4. Example contexts of the attention maps, fixed from the masks before any attention is read:

       python -m mvp.explain.revsi_colour_report --freeze

5. Reports (per-item records, room-level effects, tables):

       python -m mvp.explain.revsi_heading_report
       python -m mvp.explain.revsi_colour_report

6. Figures:

       python -m mvp.explain.revsi_heading_figs

7. This manifest:

       python -m mvp.explain.revsi_heading_manifest --job <job id>

Add `--smoke` to steps 5 and 6 to read the smoke outputs instead (`results/revsi/*/smoke`).
