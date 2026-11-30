# SpaceTime-VLM coding-agent handoff

Start here in the extracted directory. This package specifies the next ReVSI observer-heading experiments, the colour-versus-direction attention comparison, and the remaining VSI component studies. The inputs and CPU preflight are prepared. New model measurements must be run in the research repository with access to its checkpoints and videos.

## Instruction to the coding agent

Use the existing SpaceTime-VLM research checkout and its inference code. Run the CPU preflight below. Implement the study in the order in `agent/RUNBOOK.md`. Use the packaged manifests as the authoritative input lists. Reuse the discovery-fitted subspaces, unedited results, object masks and patch hooks wherever they match the specified model, scene, frame indices and positions. Deliver the per-item records, room-level effects, plots and reproducibility report listed in the runbook. Give the colour study its own result section. Work in a separate output namespace for each experiment and preserve the previous outputs.

## First command

```sh
python3 tools/verify_handoff.py
```

The check uses only the Python standard library. It verifies every packaged file against `SHA256SUMS`, the split and pair counts, option mappings, reflections, the wording diagnostic and the colour contexts. GPU hook checks come later in the research checkout.

## Read in order

1. [Full study plan](plan/Study_plan.md) is the canonical scientific narrative. The same plan is available in [editable Word](plan/SpaceTime_VLM_Interpretability_Study_Plan.docx) and [PDF](plan/SpaceTime_VLM_Interpretability_Study_Plan.pdf). It now includes the appearance-versus-geometry experiment.
2. [Execution runbook](agent/RUNBOOK.md) gives dependencies, stages, controls, scoring and required outputs. [Colour and direction](agent/COLOUR_DIRECTION.md) specifies the new prompt pair, attention extraction and optional causal manipulation.
3. [Input catalogue](agent/INPUTS.md) gives the unit and use of every manifest. [Original ReVSI heading specification](plan/revsi_heading_protocol.md) records the design immediately before the split was applied. Use the frozen files in `inputs/` for selection.
4. `reference/` contains prior reports, the candidate inventory, the original pilot and historical VSI-Bench documents. Use the historical files to interpret earlier experiments. Some early selection proposals have been superseded.

The package assumes an existing cluster checkout. Model weights, the video corpus, learned bases, per-frame masks, prior raw outputs and GPU job launchers live there. The preflight establishes package integrity. Compatibility with those assets must be verified in that checkout.
