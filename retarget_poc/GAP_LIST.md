# Retargeting proof of concept: gap list (v1, 2026-11-19, Hongyi)

Question: **what is minimally missing to reproduce one external demonstration in our Isaac scene?**
Scope: one external source, one task (relational placement), no full pipeline.
Status: v1 (2026-11-19). v0 was derived from the code at `baseline-v1` (f0e40d6) and the source descriptions; real clips:
RH20T (section 6) and Language-Table (section 7). Items marked *(verify)* still need checking on real data.

## 1. What the current pipeline actually consumes

| Item | Value in our scene | Code |
|---|---|---|
| Demonstration | **two key frames**: demo start and demo end. The end frame is the target teleported to its goal (no arm motion); `physics_demo` mode instead lets the scripted expert execute the demo and renders after the arm is home | `scripts/gen_dataset.py`, `scripts/eval_policy.py` (`demo_frames`, `demo_frames_physics`) |
| Cameras per frame | external "overhead" RGB 448x448 (eye (0.70, 0, 1.45), looking at (0.34, 0, 0.45), 20 deg off vertical, f ~ 453 px) + both wrist cameras 224x224 (f ~ 179 px, arms at home) | `layout.py`, `isaac_scene.py`, `train/icl/camera.py` |
| Query | execution start frame, same three cameras | `eval_policy.py` |
| Model output | pick pixel + goal pixel on the overhead 16x16 grid, unprojected to the table plane; the nearest cylinder (privileged positions) is picked; the scripted expert executes | `train/icl/model.py`, `eval_policy.py` (`predict`, `run_execution`) |
| Task vocabulary | white cup (solid cylinder r 3.2 cm, h 10.5 cm) as reference; target + 1-4 distractors = cylinders r 2 cm, h 5 cm in 6 colours; relation in {left +y, right -y, front -x, behind +x} of the **robot base frame**; goal 12-14 cm from the cup centre | `tasks.py`, `layout.py` |
| Workspace limits | table top z 0.45 m; objects in pick boxes x 0.16-0.36, abs(y) 0.04-0.40; >= 11 cm between objects; target starts >= 10 cm from its goal | `layout.py`, `tasks.py` |

Consequence: a demonstration is fully described by a **scene record**: objects (kind, colour, start xy), target, reference,
and the target's end xy. This is the same record as `pair["demo"]` in a dataset `index.jsonl`; the simulator renders
the frames and the scripted expert does the motion. **Hand or gripper poses and trajectories are not used by the
current model at all.**

## 2. Gap list for one example

| # | Item | Needed now? | What the external clip must give | Ways to fill a gap |
|---|---|---|---|---|
| A | Object identity and correspondence (target, reference, distractors) | **yes** | object labels or IDs, or language naming them | map by hand to {cup, coloured cylinder}; colour is the only identity cue our model has, other shapes are out of distribution |
| B | Start positions on the table plane, in the robot base frame | **yes** | object 3D positions, or 2D positions + camera intrinsics/extrinsics + table plane | calibrated extrinsics / depth; or a table-plane homography from 4 known points; or manual clicking |
| C | End position of the target (gives relation and offset) | **yes** | same as B at the end time | as B; the relation must be expressed in the robot frame (the demonstrator's "left" is not necessarily the robot's +y) |
| D | Time segmentation: start frame (before first contact) and end frame (after release, hand out of the scene) | **yes** | action segments or timestamps | manual timestamps; hand-box absence |
| E | Fit into our training distribution: pick boxes, 12-14 cm offset, >= 11 cm spacing, 1-4 distractors | **yes** (otherwise out of distribution) | metric layout from B/C | translate/scale the layout keeping relation and order; record the transform; report it as a change |
| F | Camera views (overhead 448 + two wrists 224) | only for raw frames | the same viewpoints | none in practice: external clips have one different view and no wrist views; the re-render route gets them from the simulator |
| G | Visual appearance (real textures, hands, lighting) | only for raw frames | - | not fixable now; measure it instead |
| H | Hand/gripper pose and trajectory | **no** | (MANO, keypoints, TCP) | needed later only for a learned motion head (e.g. the flow-matching variant) or for rendering a human/robot doing the demo |
| I | Object models (mesh, scale, mass, friction) | no, if objects are mapped to our primitives | scanned meshes or CAD | needed only to bring the real objects into the sim; the scripted grasp assumes our cylinders |
| J | Contact/force information | no | - | - |
| K | Task semantics: our task is "target to a relation of a **reference object**" | **yes** | a clip whose goal is defined relative to another visible object | clips with an absolute goal ("move the block to the right", RH20T `task_0004`) have no reference; a marked "designated location" (`task_0008`) can be modelled as the reference only if the marker is an object our scene has (e.g. stand in a cup) |

## 3. Two routes for the proof of concept

- **R1 transcribe and re-render (main route).** External clip -> scene record (A-E) -> the simulator renders demo start/end
  -> frozen model -> scripted execution under physics -> judge. Tests whether the policy follows a demonstration whose
  content came from outside the simulator. Gaps: A-E only.
- **R2 raw frames (diagnostic).** External start/end frames are fed in the overhead slot (wrist slots: simulator frames
  or blanks). Expected to fail. It measures the visual domain gap (F, G) rather than closing it.

## 4. Candidate sources (one will be chosen)

| Source | Human video | Camera calibration | Object identity / pose | Time segments | Access | Fit to our task |
|---|---|---|---|---|---|---|
| RH20T | yes, each robot sequence has a paired human demonstration | cameras calibrated to the **robot base** (per project page); depth optional | language task description only, no object poses | *(verify)* | no registration; Google Drive / Baidu; smallest RGB package 4.4 GB (320x180) | `task_0004` "Pick up the small block on the left and move it to the right", `task_0008` "Grab the block and place it at the designated location", `task_0088` pick-and-place with obstacles, `task_0091` box to box (sorting-like) |
| HOT3D | egocentric (Aria, Quest 3) | camera poses from motion capture | 6DoF object poses + 33 scanned meshes + hand poses (MANO/UmeTrack) | *(verify)* | license agreement, toolkit | rich 3D, but scripted relational placements *(verify)* |
| HOI4D | egocentric RGB-D | per-frame camera pose *(verify)* | category-level object pose, hand pose, action segmentation | yes | request form | pick-and-place subset *(verify)* |
| Something-Else (SSv2) | yes, single phone view | none | per-frame boxes of hands and objects, caption nouns | clip = one action | SSv2 registration | labels "Putting something next to / behind / in front of something" exist (no "left of"); hand-held camera, no metric reference |
| **Language-Table** (Google, real) | **no**: an xArm pushes blocks (teleoperated), real camera images | none published, but a fixed camera per station and the board (= the official workspace rectangle) is fully visible; robot proprioception gives a check | language only; 8 blocks (4 colours x 2 shapes) | episode = one relabelled instruction segment | public GCS bucket, no registration; 1024 shards x ~0.42 GB (0.1.0), ~440 episodes per shard; repo Apache-2.0 | **~23 % of episodes are "block X to the left/right/above/below of block Y"** = our relation family with a block as the reference |

Checked so far: **RH20T `task_0008`** (section 6): B-E can be filled, K blocks. **Language-Table** (section 7, 2026-11-19):
K is satisfied; transcribed and replayed. A self-recorded phone video (`RECORDING_GUIDE.md`) stays optional (no
suitable objects at hand, user 2026-11-19).

## 5. First evidence for route R1 (hand-written records, no external clip yet)

`replay_record.py` + `records/handmade_left_{red,blue}.json`, checkpoint `gate_m1_ptr_s0` (the 84/100 model), one
episode per cell, 2026-11-18 on the RTX 5090 container (results `results/handmade_left_*.json`):

| Demonstration record | informative (teleport end) | physics_demo (expert executes demo) | no_demo |
|---|---|---|---|
| red cylinder moved to the left of the cup | picks red, success, goal error 0.6 cm | picks red, success, 0.5 cm | picks blue, fails |
| blue cylinder moved to the left of the cup | picks blue, success, 0.7 cm | picks blue, success, 0.7 cm | picks red, fails |

The execution scene is identical in all six runs; only the demonstration record changes. So a scene record written
outside the simulator is enough to steer the frozen policy: route R1 works once A-E are filled. This is n = 1 per cell
with a hand-made record, not yet a transcribed external clip.

Two observations for the gap list:
- The overhead camera looks at the robot from the far side of the table, so the robot's "left" (+y) appears on the
  **right** of the cup in the image. Gap C (frame mapping) is real even inside our own data.
- A layout from a seed-sampled execution variant put the goal in a corner of the arm's box (x 0.167, y 0.389): IK failed
  and the arm pushed the cup. Records must keep goals inside the reachable box; `check_layout` only checks the box
  bounds, not IK, so record transcription should prefer interior goals.

## 6. One real external clip: RH20T cfg3 `task_0008` scene 1, human demonstration

"Grab the block and place it at the designated location" (a wooden block is put on a black dot on a cardboard sheet;
8 cameras, 320x180, ~8 s). Files: `records/rh20t_t8s1_annot.json` (annotations), `records/rh20t_t8s1_annot_3d.json`
(result), `rh20t_triangulate.py`. Frames are local only (`out/rh20t_t8s1/`; volunteers' hands and bodies are visible,
do not publish them).

| Gap | What this clip gave | Result |
|---|---|---|
| Access | only whole-config archives (320x180 cfg3 RGB 4.75 GB; 640x360 26 GB); Google Drive answers "quota exceeded", Baidu needs an account; a Hugging Face mirror (`tonyfanggalaxies/RH20T`) allowed downloading only the first 320 MB of the sorted tar (tasks 0001-0010) with parallel range requests | solved, ~10 min |
| A identity | language only ("the block", "designated location") | by hand: block -> target, dot -> reference |
| B/C positions | no depth in the colour package, no object annotations; calibrated cameras | 4 views annotated by eye on the first/last frames, triangulated in the robot base frame: dot (0.582, 0.000, -0.005), block start top (0.592, -0.147, 0.066), block end top (0.574, -0.002, 0.058); reprojection 0.1-4.3 px, leave-one-out <= 6.3 px; block end within 0.8 cm of the dot, top 6.2 cm above the table -> about 1 cm accuracy |
| Calibration association | the scene's calibration id is in `metadata.json` of the LowDim package (11 GB, not downloaded); nearest earlier calibration is 1913 h older, one camera of the video (135122079769) is missing from it | the 4-view consistency above suggests the calibration still holds for these cameras |
| D time | first and last frames work (the hand has left the board at the end) | solved |
| E workspace | RH20T base frame: table at z = 0, objects at x ~ 0.58 m; ours: table at z = 0.45, boxes x 0.16-0.36 | a translation; the 14.7 cm move fits our 10 cm minimum |
| **K task semantics** | the goal is a **marker location** (offset 0), not a relation to an object | **blocking**: our relational model only knows "12-14 cm to the left/right/front/behind of the cup". The other cfg3 pick-and-place tasks are also "on/into a receptacle or marker" (scale, pen holder, rack, box to box) |

Conclusion for RH20T: everything up to the metric start/end layout can be recovered in ~1 h of work per clip
without depth, but its tasks do not contain our relation family. `task_0091` (box to box) is closer to our
**sorting** task than to relational placement.

## 7. Language-Table: external demonstrations of our task family, transcribed and replayed (2026-11-19)

Source: Google's Language-Table real-robot data (xArm pushing 8 blocks on a board, one fixed RGB camera per station,
crowd-relabelled instructions). Public GCS bucket `gs://gresearch/robotics/language_table/0.1.0/`; one shard
(`language_table-train.tfrecord-00000-of-01024`, 0.43 GB, 445 episodes) downloaded to `sources/language_table/`
(`tools/fetch_gcs.sh`: 16 parallel range requests; one connection was throttled to ~30 KB/s). Read without TensorFlow
by `lt_scan.py` (small protobuf reader). No people in the frames.

| Gap | What Language-Table gave | Result |
|---|---|---|
| **K task semantics** | instructions such as "push the blue triangle to the right side of the green circle", "slide the green circle above the green star" | **satisfied**: 103 of 445 episodes (23 %) are "block X left/right/above/below block Y" (`lt_scan.py filter`, `results/lt_s0_filter.txt`, diagonal and "move your arm" excluded); ~35 of them have >= 20 steps. Over the whole set (442k episodes) that is of the order of 10^5 |
| A identity | language names colour + shape; blocks found by colour segmentation (`lt_transcribe.py blobs`), shapes assigned by eye | ref block -> white cup, target and distractors -> cylinders of their colour. Language-Table has two blocks per colour: duplicates are recoloured with free colours of our palette (recorded) |
| B positions | no published calibration, but the board is the official workspace rectangle x 0.15-0.60, y +-0.3048 m (`constants.py`) and fully visible | `lt_calib.py`: board edges refitted to the wood/blue boundary, homography per episode (stations differ). **Check against the robot's own effector positions**: a single fitted effector-tip height (3.5-4.3 cm above the board, plausible for a pushing tool) leaves 0.9-2.7 cm mean residual over 5 episodes / 5 stations (`out/lt_s0_k*/calib_overlay.jpg`). Block positions = blob centroid dropped by 2.5 cm along the camera ray |
| C frame | the camera faces the robot: annotators' "right" = robot's left (+y), "above" = towards the robot (-x) | relation computed geometrically in the robot frame: "right side of" -> our **left**, "above" -> our **front**. Off-axis angle 4-14 deg, goal snapped to the axis (recorded). Our overhead camera also faces the robot, so the image-level left/right agree between the two datasets |
| D time | episodes are segments cut from long teleoperated play: the effector is still on the board at the end and sometimes hides the target (k12, k14 unusable for that reason); first/last frame of the segment otherwise work | pick segments whose target is visible in the last frame |
| E workspace | blocks are dense (4-5 cm apart) and the goal offsets are ~3.7 cm (blocks touching) | goal offset set to 13 cm along the relation axis; start layout scaled about the ref by the factor closest to 1 that fits our boxes (x0.99 / x1.81 / x2.45); distractors that violate the 11 cm spacing moved to the nearest admissible spot (1-22 cm, recorded) or dropped; <= 3 distractors |
| F/G views, appearance | single real view, pushing robot instead of our arm | not used (route R1 re-renders) |

Transcribed demonstrations (`records/lt_s0_k{36,103,24}.json`, annotations `*_annot.json`, layouts `out/lt_s0_k*_layout.jpg`):
k36 "push blue triangle to the right side of the green circle" -> blue cylinder **left** of the cup;
k103 "slide the green circle above the green star" -> green cylinder **front** of the cup;
k24 "move yellow heart above green star" -> yellow cylinder **front** of the cup.

R1 with the frozen `gate_m1_ptr_s0` checkpoint (one episode per cell; results `results/lt_s0_k*.json`; logs and frames
stay local in `logs/`, `out/`):

| Execution scene | informative | physics_demo | no_demo |
|---|---|---|---|
| **one shared scene** (cup + red/green/blue/yellow cylinders, `records/lt_s0_k*_shared.json`), three Language-Table demos | **3/3**, right colour every time, goal error 0.2-0.5 cm | **3/3** | 1/3 (always picks yellow and goes to "front": right only for k24) |
| sampled by `execution_variant`, seeds with interior goals (`pick_exec_seed.py`; 2 per demo) | **6/6**, 0.1-1.4 cm | **6/6** | 2/6 |
| seed 0 (first run) | 1/3: k36 goal in the box corner (IK fails, same corner as section 5), k103 2.4 cm > 2 cm tolerance | 1/3 (k36 corner, k24 2.3 cm) | 2/3 |

Figures and videos for the team (shared separately, not in git): `share/` (`fig_story.jpg`, `fig_compare_first_last.jpg`, `videos/*.mp4`; README there). They come from a re-run with video recording (`replay_record.py --video 5`, physics_demo + no_demo): with demo 3/3, without 1/3, same picks as above.
Reading: **in one and the same execution scene, the demonstration taken from a real external video decides which
cylinder is moved (blue / green / yellow) and where it goes (left / front)**; without a demonstration the policy repeats
one guess. The failures seen are execution-side (box-corner goals, the model's ~2 cm goal precision), not
transcription-side. n = 1 per cell, 3 source episodes.

Limits: Language-Table is a robot demonstration (not a human hand) and blocks, not a cup; the reference identity is
mapped by hand; the layout is rescaled (E). Not yet tested: route R2 (raw Language-Table frames in the overhead slot)
and more episodes (the transcription takes ~10 min per episode; colour blobs + shape-by-eye is the manual part).

## 8. Answer so far

To reproduce one example with the current model, we minimally need **object correspondence, start and end positions of
the objects on the table in the robot frame, and the start/end time stamps**, plus a documented rescaling into our
workspace. Hand poses, trajectories, object meshes and forces are not needed for this model.

The real clips add a fifth, binding requirement: **the external task must belong to our task family** (gap K).
RH20T (calibrated multi-view, human) gives positions at ~1 cm but fails K. Language-Table (robot, one fixed camera)
passes K for about a quarter of its episodes, and its board gives positions at ~1-2 cm through a homography checked
against proprioception; three of its demonstrations, transcribed and re-rendered, steer the frozen policy in a shared
scene (3/3 vs 1/3 without demonstration). The binding costs for this source are D (segment ends with the effector in
view) and E (dense layouts and short offsets need rescaling). A phone video (`phone_transcribe.py`, `RECORDING_GUIDE.md`)
would add a human-hand example of the exact task; it is optional now.
