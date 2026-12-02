# Ablation positions vs sizes: the build

From pipeline_v4's root (index.csv `a48e7c49011854a67222ec0f7d57b7384945d22ec9769d260ef825583397d2c8`), at `b9ee1ee1f6`.

- subset: 2112 of 5125 analysed questions (SHA-256 `70902174ec8a40138b0a026596d8a52cde6b2824bcb1cf2ba3d01c0a6da5e2c2`), 211 of 287 scenes aligned
- tasks with 30 subset questions or more: obj_appearance_order, object_abs_distance, object_counting, object_rel_direction, object_size_estimation
- repeats removed: 2745, in 744 questions
- scenes whose pairs' median position term is over 1.0 m: 9: arkitscenes/42897647, arkitscenes/42897688, arkitscenes/42899696, scannet/scene0496_00, scannet/scene0696_01, scannetpp/27dd4da69e, scannetpp/3db0a1c8f3, scannetpp/7831862f02, scannetpp/f3d64c30f8

| Root | index.csv SHA-256 | sheets digest |
|---|---|---|
| repeats_removed | `cc37e5a7241c85e84822eb7bb651740b37a124e04265e9aa98dd6e08dc39965b` | `526069d18e164cf06a5fd141872571f7565b901f269d9feb88cd6a4a907a816d` |
| gold_positions | `cc37e5a7241c85e84822eb7bb651740b37a124e04265e9aa98dd6e08dc39965b` | `67ad285686238a095ea1bd3ca4ee109a5dafe6525d8d8427b6b831cac2c5c60b` |
| gold_sizes | `cc37e5a7241c85e84822eb7bb651740b37a124e04265e9aa98dd6e08dc39965b` | `ea838a88481aa8b33dbc0b7fe6a50b883455e797e23c4d2601eae5946c27086b` |
| gold_both | `cc37e5a7241c85e84822eb7bb651740b37a124e04265e9aa98dd6e08dc39965b` | `641172a5f91c84eb102b428b961ca8d8ddb28c5315a5fa6cb37415ec7503fe28` |

Why questions are out:

| Status | Questions |
|---|---:|
| out: a named class has fewer rows than gold objects | 2179 |
| in | 2112 |
| out: scene not aligned | 421 |
| out: names no object | 287 |
| out: gold has no object of a named class | 126 |

| Question type | Questions | In the subset | With repeats removed |
|---|---:|---:|---:|
| obj_appearance_order | 618 | 216 | 216 |
| object_abs_distance | 833 | 456 | 0 |
| object_counting | 565 | 331 | 210 |
| object_rel_direction_easy | 217 | 95 | 0 |
| object_rel_direction_hard | 373 | 178 | 0 |
| object_rel_direction_medium | 378 | 186 | 0 |
| object_rel_distance | 710 | 8 | 0 |
| object_size_estimation | 951 | 634 | 313 |
| room_size_estimation | 287 | 0 | 0 |
| route_planning | 193 | 8 | 5 |

The pairs (per subset question and paired row):

| Measure | n | mean | std | median | p10 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| dissimilarity (m) | 5134 | 1.252 | 1.271 | 0.846 | 0.289 | 2.746 |
| position term (m) | 5134 | 0.666 | 1.069 | 0.290 | 0.106 | 1.751 |
| size term (m) | 5134 | 0.586 | 0.473 | 0.477 | 0.114 | 1.170 |
| moved by gold positions (m) | 5134 | 0.868 | 1.145 | 0.458 | 0.163 | 2.176 |
| longest side ratio | 5134 | 1.081 | 0.683 | 0.993 | 0.480 | 1.705 |
| height ratio | 5134 | 1.335 | 3.972 | 0.980 | 0.333 | 1.825 |
| over 1.5x (longest side) (%) | 5134 | 15.6 | 36.3 | 0.0 | 0.0 | 100.0 |

Notes from reading the sheets (as experiment 7 lists them):

- arkitscenes/42446049 pipeline stove: arkitscenes__42446049/subset-uniform16/sheets/stove has other tracks or frames than another folder
- arkitscenes/42446049 pipeline stove: arkitscenes__42446049/subset-uniform16/sheets/stove+washer has other tracks or frames than another folder
- arkitscenes/42898849 pipeline room: arkitscenes__42898849/subset-uniform16/sheets/room has other tracks or frames than another folder
- arkitscenes/42898849 pipeline room: arkitscenes__42898849/subset-uniform16/sheets/table+room has other tracks or frames than another folder
- arkitscenes/42899612 pipeline room: arkitscenes__42899612/subset-uniform16/sheets/stairs+room+nightstand+window+bed+wall has other tracks or frames than another folder
- arkitscenes/47115469 pipeline bathtub: arkitscenes__47115469/subset-uniform16/sheets/door+room+window+bathtub+shower_stall has other tracks or frames than another folder
- arkitscenes/47204607 pipeline room: arkitscenes__47204607/subset-uniform16/sheets/table+room has other tracks or frames than another folder
- arkitscenes/47331970 pipeline room: arkitscenes__47331970/subset-uniform16/sheets/room has other tracks or frames than another folder
- arkitscenes/47331970 pipeline room: arkitscenes__47331970/subset-uniform16/sheets/sofa+room has other tracks or frames than another folder
- scannet/scene0030_02 pipeline room: scannet__scene0030_02/subset-uniform16/sheets/room has other tracks or frames than another folder
- scannet/scene0207_02 pipeline door: scannet__scene0207_02/subset-uniform16/sheets/door+room has other tracks or frames than another folder
- scannet/scene0663_00 pipeline door: scannet__scene0663_00/subset-uniform16/sheets/door has other tracks or frames than another folder
- scannet/scene0663_00 pipeline door: scannet__scene0663_00/subset-uniform16/sheets/door+keyboard+telephone+monitor+window has other tracks or frames than another folder
- scannet/scene0663_00 pipeline door: scannet__scene0663_00/subset-uniform16/sheets/door+window has other tracks or frames than another folder
- scannet/scene0663_00 pipeline door: scannet__scene0663_00/subset-uniform16/sheets/trash_bin+telephone+monitor+door+window has other tracks or frames than another folder
- scannet/scene0663_00 pipeline door: scannet__scene0663_00/subset-uniform16/sheets/window+trash_bin+telephone+chair+door has other tracks or frames than another folder
- scannet/scene0671_01 pipeline chair: scannet__scene0671_01/subset-uniform16/sheets/chair+room has other tracks or frames than another folder
- scannetpp/5942004064 pipeline room: scannetpp__5942004064/subset-uniform16/sheets/heater+room has other tracks or frames than another folder
- scannetpp/5942004064 pipeline room: scannetpp__5942004064/subset-uniform16/sheets/pillow+room has other tracks or frames than another folder
- scannetpp/5942004064 pipeline room: scannetpp__5942004064/subset-uniform16/sheets/plant+room has other tracks or frames than another folder
- scannetpp/5942004064 pipeline room: scannetpp__5942004064/subset-uniform16/sheets/room has other tracks or frames than another folder
- scannetpp/5942004064 pipeline room: scannetpp__5942004064/subset-uniform16/sheets/table+room has other tracks or frames than another folder
- scannetpp/acd95847c5 pipeline computer tower: scannetpp__acd95847c5/subset-uniform16/sheets/laptop+power_strip+computer_tower+heater+door has other tracks or frames than another folder
- scannetpp/e7af285f7d pipeline room: scannetpp__e7af285f7d/subset-uniform16/sheets/room has other tracks or frames than another folder
