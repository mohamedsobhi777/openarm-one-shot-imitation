# Experiment reference

Detailed commands and findings for the OpenArm experiments. Commands below assume
the repository root unless a different working directory is shown. For installation
and the released checkpoints, start with [the setup guide](SETUP.md).

The current source includes experiments newer than the `baseline-v1` release.
That release contains `gate_m1_ptr_s0` and `sort_m4_s0`; later checkpoints and the
expanded sorting training set are not included in it.

## Reproduce

Simulator steps run from the project root through `openarm_isaac/run_isaac.sh <script> [args]`:

```bash
R=openarm_isaac/run_isaac.sh
$R openarm_isaac/scripts/expert_check.py 20 3                     # scripted pick-and-place, 20 episodes, seed 3
$R openarm_isaac/scripts/task_check.py 8 0                        # relational tasks with the judge
$R openarm_isaac/scripts/sort_check.py 12 0                       # sorting episodes under physics
$R openarm_isaac/scripts/gen_dataset.py openarm_isaac/data/rel_train 3000 1   # val: 300 pairs seed 2, test: 300 seed 3
$R openarm_isaac/scripts/gen_sort_dataset.py openarm_isaac/data/sort_train 1500 1
```

Token caches and training run from `openarm_isaac/train`:

```bash
P="env -u PYTHONPATH .venv/bin/python"
for s in rel_train rel_val rel_test; do $P -m icl.cache_tokens ../data/$s --out tokens_pool2 --overhead-grid 16; done
$P -m icl.cache_rgb ../data/rel_train --tokens-dir tokens_pool2       # cell colours, only for --rgb
$P -m icl.train ../data/rel_train ../data/rel_val --out ../runs/main_m1_s0 --tokens-dir tokens_pool2 --seed 0 --steps 8000 --demo-pointer
$P -m icl.eval_ckpt ../runs/main_m1_s0/best.pt ../data/rel_test --name test   # per-object metrics and swap tests
$P -m icl.state_oracle ../data/rel_train ../data/rel_val --out ../runs/oracle_s0 [--match]   # exact-state diagnostic
$P -m icl.train_sort ../data/sort_train ../data/sort_val --out ../runs/sort_m0_s0 --steps 20000 --seed 0   # sorting (token cache: tokens/)
$P -m icl.eval_sort_ckpt ../runs/sort_m0_s0/best.pt ../data/sort_test --name test   # sorting: no-demo and swapped-demo controls
```

Options of the sorting model (`icl.train_sort`), with the letters used in the report: `--demo-pointer` (P, pointer
to each demonstrated object and appearance match), `--goal-given-pick` (G), `--dest-pointer` (D, pointer to where
each demonstrated object was put), `--rule-aug 0.5` (R, frames relabelled under other demonstrated rules),
`--joint-stop` (S, stopping is one more class in the softmax over the patches), `--app-context` (N, the appearance
embedding reads the neighbouring patches). The last model of the report uses all six for 15000 steps. Later
variants: `--stay-pointer` (K, a third pointer to the objects the demonstration left on the table; a patch that
matches one of them better than any moved object loses pick evidence), `--balance-stop` (B, loss weights that make
stopping and going on weigh the same for every pair of counts), `--type-match` (T, a loss that trains the match
directly on pairs of objects labelled same type or not; the forward pass that decides is unchanged), `--nodemo-aug p`
(with probability p a training sample is shown a demonstration without a step, one frame only, and the label is to
stop; with `--nodemo-keep-id` the last frame of the demonstration, shown alone, keeps the frame index it has in the
full demonstration, otherwise the one frame always has index 0),
`--stay-gain g` (the gate of the stay pointer multiplied by g; 1 in all runs of the report unless stated),
`--local-pick` (L, a diagnostic), and `--max-pairs N` for the data-size runs. `data/sort_train3k` is the training set extended to 3000 pairs (2146 with seen rules).
The training runs of the report were executed on Colab GPUs: `[TRAIN=sort_train3k] train/colab_sort_queue3.sh
<jobs file>` on the VM (the job files `train/colab_sort_jobs_*.txt` hold the exact options of every run),
`colab_sync.sh` on the laptop to copy the outputs and release the runtime when the queue has ended. The runs with
`--type-match` (`sort_m8_*`) were trained on the laptop GPU instead (2.5 steps/s, 100 minutes for 15000 steps):

```bash
cd openarm_isaac/train
for s in sort_val sort_test sort_test2 sort_test3 sort_held sort_train; do env -u PYTHONPATH .venv/bin/python -m icl.cache_sort_tokens ../data/$s; done
env -u PYTHONPATH .venv/bin/python -m icl.train_sort ../data/sort_train ../data/sort_val --out ../runs/sort_m8_s0 --steps 15000 --seed 0 \
  --demo-pointer --goal-given-pick --dest-pointer --rule-aug 0.5 --joint-stop --app-context --stay-pointer --type-match --max-pairs 1082
for s in test test2 test3 held; do
  env -u PYTHONPATH .venv/bin/python -m icl.eval_sort_ckpt ../runs/sort_m8_s0/best.pt ../data/sort_$s --name $s          # decisions, controls
  env -u PYTHONPATH .venv/bin/python -m icl.eval_type_match ../runs/sort_m8_s0/best.pt ../data/sort_$s --name $s         # type separation of the match
  env -u PYTHONPATH .venv/bin/python -m icl.dump_sort_pointers ../runs/sort_m8_s0/best.pt ../data/sort_$s ../runs/sort_m8_s0/pointers_$s.json all
done
```

Evaluated on the laptop, a checkpoint trained on Colab gives the same result to within 3 of 600 episodes.

Closed-loop evaluation of a checkpoint in the simulator (modes: informative, no_demo, final_only, wrong_demo, switch,
switch_obj, scripted = the expert executes the true decision):

```bash
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_policy.py openarm_isaac/runs/gate_m1_ptr_s0/best.pt 100 0
openarm_isaac/run_isaac.sh openarm_isaac/scripts/eval_sort.py openarm_isaac/runs/sort_m4_s0/best.pt 50 100 --modes informative
openarm_isaac/isaac_queue4.sh full openarm_isaac/runs/sort_m4_s0/best.pt   # sorting: informative, rule switch, controls
openarm_isaac/isaac_matched.sh main openarm_isaac/runs/sort_m8_s0/best.pt  # the same stage with the frames compressed as in the datasets (--jpeg 92)
openarm_isaac/isaac_render_noise.sh openarm_isaac/runs/sort_m8_s0/best.pt,openarm_isaac/runs/sort_m4_s0/best.pt 100 100 6 3 0 92   # decisions on six renders of 100 pairs, both encodings
```

Use `--jpeg 92` (or the `isaac_matched*.sh` wrappers) for any new closed-loop run: the datasets store JPEG frames and
the models were trained on tokens of those files. Runs made before 2026-11-17 encoded the rendered image directly;
their output files have no `jpeg` field.

`eval_sort.py` has the same controls for sorting plus `switch` (the same scene executed under two demonstrated
rules) and `physics_demo` (the demonstration is executed by the scripted expert instead of rendered by teleporting;
`eval_policy.py` has the same mode for the relational task).

Tables and figures of the report are generated from the run files (system Python with numpy and matplotlib):

```bash
cd openarm_isaac/train
python3 figs/tables.py sort test                 # offline sorting table; also: main, closed, sortclosedcmp, sortswitch,
python3 figs/tables.py sortpaired sort_m2_s0 sort_m4_s0   # sortseeds, sorterrors, sortpicks (see the docstring)
python3 figs/fig_sort_errors.py /tmp/sort_errors.png test
```

## Detailed findings

Every number below is traceable to a log or metrics file in this repository; the report has the details.

- The scripted expert succeeds in every physics check run so far (40/40 placements, 8/8 judged relational tasks,
  7/7 sorting episodes after three revisions).
- Fixed demonstration/execution pairs are memorised. Re-pairing demonstrations across scenes and augmenting labels
  makes the relation transfer: the goal follows a swapped demonstration's relation in 98% of validation queries.
- The same model, trained for up to 7000 steps, ignores **which object** the demonstration moved: its picks are at
  chance among the cylinders that can legally reach the goal, and a demonstration of another colour does not change
  the pick (`icl/diag.py` swap tests, now computed at every evaluation).
- A state oracle (`icl/state_oracle.py`, exact positions and colours) shows this is a learning-dynamics effect, not
  missing information: the plain Transformer learns the goal first and only later, abruptly, the object rule
  (pick loss 0.5 -> 0.01 between 10k and 14k steps), while an explicit pointer-and-match pathway learns it within 2000.
- Image model, validation (seed 0): the unchanged model at 20k steps also makes the late transition (both pick and
  goal right 0.95, follows a swapped demonstration 0.90); the pointer-and-match model (`--demo-pointer`) reaches 0.99
  in 8000 steps (follows 0.99, held-out combinations 0.98).
- Relational task, test split: three seeds of the pointer-and-match model are right in 99% of the queries (97% on
  held-out combinations). Closed loop under physics (`scripts/eval_policy.py`): 84 of 100 tasks completed with an
  informative demonstration, the decision right in 96; the scripted executor given the true decision completes 94;
  20% without a demonstration, none with the demonstration of another task; shown one scene with two different
  cylinders moved, the robot moves the demonstrated one in 199 of 200 executions.
- Action heads in place of the pointer heads (`icl/action_heads.py`, `icl/train_heads.py --head regress|flow`;
  runs `head_regress_s0..s2`, `head_flow_s0..s2`; settings of the main pointer runs: 8000 steps, batch 32,
  `--demo-pointer`, `tokens_pool2`; `figs/tables.py relheads`). One action token reads the external query tokens
  (plus fixed patch-centre features and the appearance match) through two cross-attention blocks and outputs the
  pick and goal pixels; regression with an L1 loss, or rectified flow with ten Euler steps at test. Test split,
  object and goal within 2 cm: pointer heads 295, 296, 297 of 300; regression 278, 275, 266; flow 220, 160, 197.
  The object is right as often (0.98-1.00 per object, swapped demonstration followed 0.96-0.98); the goal is not
  (within 2 cm 0.99 / 0.91 / 0.65; median error 0.66-0.68 / 0.70-0.94 / 1.36-1.84 cm). Pooled McNemar against
  the pointer heads: 81 vs 12 and 318 vs 7 queries right with only one of the two, p < 1e-4. The flow error is a
  bias, not sampling noise (`icl/eval_flow_samples.py`): 16 draws spread by a median of 0.5-0.7 cm; integrating
  from zero noise or averaging 16 draws gives 0.77, 0.62, 0.73 instead of 0.73, 0.53, 0.66; 50 Euler steps with one
  draw give 0.61, 0.37, 0.51. The action heads had not converged (validation +8 to +38 points over the last 2000
  steps; pointer heads at most +1.3). Trained for 24000 steps (seed 0; `head_regress_24k_s0`, `head_flow_24k_s0`, and
  the pointer model `main_m1_24k_s0` with `icl.train`; `figs/tables.py relheads test 24k`): pointer 297, regression
  300, flow 299 of 300 (median goal error 0.56 / 0.59 / 0.69 cm; McNemar against the pointer 3/0 and 2/0, p = 0.25
  and 0.5). The flow samples then agree (spread 0.15 cm) and every sampler gives 0.97-1.00. The gap at 8000 steps is
  learning speed, not capacity.
- Query-side fine-tuning of the encoder (`icl/train_qft.py`; the review's frozen-versus-fine-tuned check, query side
  only, demonstration side frozen and cached as in JEDI, arXiv:2610.40356). The external query frame is encoded live
  and the last 4 of the 12 DINOv2 blocks and the final norm are trained (AdamW group with its own peak learning rate);
  demonstration frames and wrist cameras keep the cached tokens; the initial encoder reproduces the cache (cosine
  0.999 under bf16). Main model, `--demo-pointer`, 8000 steps (`figs/tables.py relheads test qft`): encoder lr
  1e-5, seeds 0-2 (`qft_lr1e5_s0..s2`) 296, 290, 298 of 300 against 295, 296, 297 frozen (pooled McNemar 11 vs 15,
  p = 0.56); 3e-5, seed 0 (`qft_s0`) 295 (4 vs 4, p = 1). Validation right after 1000 / 2000 steps 0.32-0.41 /
  0.65-0.69 against 0.16-0.19 / 0.70-0.76 frozen. Training pick and goal losses end 30-400 times lower than the
  frozen runs' (memorised training queries, no gain on new scenes). The query tokens drift (`icl/eval_qft_shift.py`,
  test): cosine with the cache 0.57-0.60 (1e-5) / 0.41 (3e-5); a shift common to all tokens carries 59-60% / 68% of
  the change (cosine 0.83-0.85 / 0.80 without it). 33 min for 8000 steps against 13-14 frozen.
  The unchanged model (no pathway) with the same fine-tuning at 1e-5, 20000 steps, seeds 0-2
  (`qft_plain_lr1e5_s0..s2`; `figs/tables.py qftplain`; frozen rows of `gate_m0_linear_s0`, `main_m0_s1`, `main_m0_s2`
  from `icl.eval_rel_rows`: 272, 257, 250 right; the stored `main_m0_s1.test.json` has 256): validation pick at chance
  with two or more legal cylinders until 11k or later (0.39-0.52); training pick loss falls only after 12k in every
  seed, as frozen (mean over 11-12k 0.40-0.46 against 0.52-0.55). Test 271, 244, 226 against 272, 257, 250 (pooled
  72 vs 110, p = 0.006); held-out combinations 25, 20, 17 against 40, 36, 35 of 49 (pooled 7 vs 56, p < 1e-4); seen
  combinations 679 vs 668 of 753 (65 vs 54, p = 0.36). With the pathway no such cost (held out 48, 47, 49
  fine-tuned vs 47, 46, 49 frozen).
- Object-token arm (`icl/object_tokens.py`; privileged object positions): the state oracle's model with the colour
  one-hot replaced by the frozen DINOv2 token interpolated at the object's projected centre (within about 1 px of the
  mask centroid; median cosine 0.98 with the token at the centroid). Test split (`figs/tables.py relheads test
  objtok`): with the pointer-and-match pathway (`--match`, `objtok_match_s0..s2`, 8000 steps) the object is right in
  all 900 queries (pointer heads miss 3), swaps followed 0.99, but the goal, regressed from the mean query token,
  misses 2 cm in 40 of 900 (pointer heads 9): 285, 289, 286 of 300 right (McNemar 40 vs 12, p = 1.3e-4). Without
  the pathway the switch to the object rule comes later than with exact states. On the oracle's 60k schedule
  (`objtok_plain_60k_s0`; same steps, batch and learning rate as `gate_m4_state_long60k_s0`, which switched at
  10k-14k) between 22k and 26k (validation pick with two or more legal cylinders 0.48 / 0.80 / 0.97 at 22k / 24k /
  26k), then 297 of 300 test queries right, held-out 49 of 49, swaps 214 of 214 (McNemar against the pointer heads
  2 vs 4, p = 0.69). On a 24k schedule (`objtok_plain_24k_s0..s2`) only seed 2 switches (14k-16k; 274 of 300); seeds
  0 and 1 end at chance (198 and 209 of 300; 0.46 / 0.50 with two or more legal cylinders, chance 0.47; swaps
  followed 0.43 / 0.48, chance 0.45). At 8000 steps (`objtok_plain_s0`) at chance too (0.48).
- Sorting (several objects, a rule to infer, a stop decision), test split of 150 pairs, episodes with every step
  right: plain model 0.30; with the pathway for the object (P + G) 0.53 in each of three seeds, but the bin is still
  chosen from the scene; with a second pointer to where each demonstrated object was put and rule relabelling
  (D + R) 0.63; with a stop decision that competes with the pick evidence and an appearance embedding that reads the
  neighbouring patches (S + N) 0.78 over three seeds. What is left is the stop decision: early stops occur only when
  one object is left to sort, and missing stops mostly where the rule leaves three objects.
- Three more sorting splits, rendered after the last model was trained (`data/sort_test2`, `sort_test3`, and
  `sort_held` with held-out rules only), keep the order of the models and the level of the last one: 0.78, 0.76 and
  0.81 on the three ordinary splits over three seeds, 0.72 with held-out rules only
  (`figs/tables.py sortsplits <seed groups>`). Held-out rules are lower (0.72 of 268 episodes against 0.81 of 332),
  mostly because they sort more types; at an equal number of types an unseen assignment costs 2 to 7 points
  (`figs/tables.py sortheld test,test2,test3,held <runs>`).
- The stop errors that remain follow two counts, the steps of the demonstration and the objects already sorted. In
  the training samples this pair of numbers alone gives the stop label of 0.85 of the samples
  (`python -m icl.sort_label_prior`), and the model's early and missing stops follow those shares cell by cell
  (`figs/tables.py sortprior`). A model whose pick and stop read single patches (`--local-pick`) makes the same
  errors, because one frozen patch token already tells how many objects are in the bins (`figs/probe_context.py`:
  0.82 against 0.35 for the majority class). The counts are not the whole account: the model goes on after the last
  object almost only where an object that must stay shares its colour or its size with a moved demonstration object
  (a half match; 0.02, 0.09 and 0.24 of the final frames with none, one, two or more; `figs/tables.py sortstopwhy`).
- The last sorting model needs its data: 0.56, 0.69, 0.80 and 0.85 of 450 test episodes with 270, 541, 1082 and 2146
  training pairs (383 and 382 episodes for two seeds on the 2146; `figs/tables.py sortsize`).
- Two remedies for the stop errors (`figs/tables.py sortnew`, `sortcompare`, `sortprior`, `sortstaycheck`).
  Balancing the counts out of the loss (`--balance-stop`) makes the errors follow the counts less but not fewer
  (503 against 504 of 600 episodes). A pointer to the objects the demonstration left (`--stay-pointer`) raises the
  episodes right on the three ordinary splits from 361 to 395 of 450 with the 1082 pairs and from 383 to 410 and 413
  with the 2146 (0.88; 0.91 and 0.92 in two seeds). A second seed on the 1082 pairs (`sort_m7_s1`) gives 398 of 450
  against 340 for the last model with that seed; both seeds get 517 of the 600 episodes. It marks every left object and removes most wrong picks and early
  stops; the model still goes on where a half match looks to the embedding almost as much like the moved type as like
  its own. Both together (`sort_m7bal_3k_s0`) do not add up: the stop errors no longer follow the counts, but 401 of
  450 episodes are right. The pointer has a cost: without a demonstration the models with it get 42, 40 and 28 of 600
  episodes right, the others 1 to 3 (last column of `sortnew`).
- What is still picked after the last object (`figs/tables.py sorthalfpick test,test2,test3,held <runs>`, from the
  decision dumps `runs/<run>/pointers_<split>.json`): almost never an object that shares nothing with a moved one,
  0.04 to 0.06 of those of the same size and another colour (orange beside yellow: 0.20 to 0.25), 0.10 to 0.17 of
  those of the same colour and the other size, 0.19 to 0.29 of those that share the colour with one moved object and
  the size with another. The frozen tokens are not the limit (`figs/probe_appearance.py`, numpy on the cached
  tokens): a linear read of the token at an object's centre and its eight neighbours gets the colour of 0.997 and the
  size of 0.999 of the test objects, and a rule that gives every object the outcome of the moved demonstration object
  of its read type is right for every object in 147 of 150 test pairs (the models with the stay pointer on the 2146
  pairs: 135 and 136 episodes in two seeds).
- Training the match directly (`--type-match`, run `sort_m8_s0`; `figs/tables.py sorttypematch`, `sortnew`,
  `sortcompare`). Measured with the model's own match (`icl.eval_type_match`), the best-scoring demonstration object
  has the colour and size of the execution object for 0.94 of the 2308 objects of the four test splits in the last
  model and with the stay pointer, 0.96 with the 2146 pairs; a same-type pair scores above a pair of the same colour
  and the other size in only 0.81 to 0.86 of the cases, above orange beside yellow in 0.78 to 0.84. With the loss on
  these scores (and the stay pointer, 1082 pairs, seed 0): 0.97, 0.92 and 0.91, and 421 of the 450 episodes of the
  three ordinary splits right against 395 without it (held-out rules: 136 against 122 of 150; 48 episodes gained and 8
  lost, p < 0.001), which is level with or above the stay pointer on twice the pairs (557 against 542 and 544 of 600).
  Episodes without the last stop fall from 66 to 31, and the stop errors no longer follow the two counts (rank
  correlations -0.49 and -0.26 against 0.89 and -0.83). On the 2146 pairs (`sort_m8_3k_s0`): 424 of 450 and 138 of
  150 with held-out rules, against 410 and 413 and 132 and 131 for the two seeds without the loss (562 against 542
  and 544 of 600; p = 0.001 and 0.004); with the loss the doubled data adds little (562 against 557). In closed loop
  the model trained on the 1082 pairs completes 42 of the 50 episodes (37 without the loss, 7 episodes gained and 2
  lost, p = 0.18; scripted ceiling 46), and the robot moves exactly the objects the rule sorts in 45 of 50. The model
  trained on the 2146 pairs completes 39 (38 without the loss); over both sizes 81 against 75 of 100 (p = 0.24) and
  64 for the last model (p < 0.001), so the offline gain of the loss is not shown in closed loop. The second seed on
  the 1082 pairs completes 40 (the seeds differ in 12 of the 50 episodes). On the 46 scenes that the scripted
  executor completes the three models complete 42, 39 and 39, and 0, 1 and 0 of the 4 in which it topples a
  cylinder. A second
  seed on the 1082 pairs (`sort_m8_s1`) gives the same 421 of 450 and 138 of 150 with held-out rules; the two seeds
  differ in 24 of the 600 episodes, and a second seed on the 2146 pairs (`sort_m8_3k_s1`) 421 of 450 and 137 of 150
  (558 of 600 against 542 and 544 without the loss, p = 0.03 for both). The closed-loop controls of `sort_m8_s0`
  (30 episodes each, `isaac_queue4.sh controls`) are low, 0, 1 and 1 completed with the final image only, without a demonstration and
  with the demonstration of another rule, but without a demonstration the robot does not hold still: it moves 100
  of the 115 objects of the 30 scenes (33 with the stay pointer alone, 11 for the last model). With the rule
  `--abstain-no-step` it stops in every first frame without a demonstration offline; `isaac_abstain.sh <checkpoint>`
  runs the two controls without a step with that rule in closed loop: the robot moves nothing in 30 of 30 scenes,
  without a demonstration and with only the final image, for `sort_m8_s0` and for `sort_m7_3k_s0`
  (`figs/tables.py sortcontrolmoves`; 30 scenes drawn with the seed of the controls, of which only the first is the
  same scene, because the controls stage draws once more per episode for the demonstration of another rule).
- The loss on the match without the stay pointer (`sort_m9_s0`, 1082 pairs, seed 0): 391 of the 450 episodes and 122
  of the 150 with held-out rules. More than the last model (361 and 110; 51 episodes gained, 9 lost, p < 0.001),
  level with the stay pointer alone (513 of 600 against 517 for both of its seeds) and less than both together (557
  and 559, p < 0.001). The match separates the types as well as with the pointer (0.974 of the objects), but the
  model still goes on in 51 of the 600 final frames (66 with the pointer alone, 30 with both): the loss sharpens the
  match and the comparison with the left objects turns it into stops. Without a demonstration this model also acts:
  it picks an object in 598 of the 600 first frames (56 of 600 episodes right), so losing the abstention is not
  specific to the pointer.
- Abstaining can be learned (`--nodemo-aug 0.1`, run `sort_m10_s0`: stay pointer and loss on the match, 1082 pairs,
  seed 0; a tenth of the training samples are shown a one-frame demonstration without a step and labelled stop).
  Without a demonstration the model stops in all 1722 frames of the four evaluation splits (`icl.eval_no_step` ->
  `<run>/nostep.json`; without the option 21 frames, and a pick in each of the 600 first frames). What it learns is
  tied to the frame index: the single frame always has index 0 in these samples, and the model stops in all 1722
  frames on the final image with index 0 but in only 20 on the final image with the index it has in the full
  demonstration, which is how the closed-loop control `final_only` passes it. With a demonstration: 417 of 450 and
  137 of 150 with held-out rules, against 421 and 136 without the option (554 against 557 of 600; 11 gained, 14
  lost, p = 0.69). The first decision follows a swapped demonstration in 480 of 499 cases. In closed loop without a
  demonstration and without the rule (`isaac_nodemo.sh` -> `eval_sort_nodemo_seed200.json`) the robot moves 0 of the
  114 objects of 30 scenes (the model without the option: 100 of 115). With a demonstration it completes 38 of 50
  episodes (42 and 40 without the option; 3 gained, 7 lost against the first seed, p = 0.34). In episodes 1 and 20
  the robot moves nothing: the model stops in the first frame, which no other model does in closed loop and this
  one does offline in 1 of 600 episodes (explained below: the frames, not the option). One seed.
  With `--nodemo-keep-id` the single frame keeps the index it has in the full demonstration (`sort_m12_s0`, seed 0):
  the model stops in 1722 of 1722 frames in all three cases of `icl.eval_no_step` (no demonstration, final image
  with index 0, final image with its own index), and with a demonstration it gets 417 of 450 and 135 of 150 with
  held-out rules (552 of 600; 9 gained and 14 lost against the model without the option, p = 0.40; 14 and 16
  against `sort_m10_s0`, p = 0.86). The second seed `sort_m12_s1` does the same: 1722 of 1722 in all three cases,
  424 of 450 and 137 of 150 (561 of 600; 15 gained and 13 lost against `sort_m8_s1`, p = 0.85). So the abstention
  is learned at no measurable cost in two seeds (417 and 424 against 421 and 421 of 450). In closed loop without a
  demonstration, with compressed frames (`isaac_matched.sh nodemo` -> `eval_sort_nodemo_seed200_jpeg.json`),
  `sort_m12_s0` moves 0 of the 114 objects of the same 30 scenes (first-frame stop logits 9.3 to 11.6). Its run
  with a demonstration was interrupted after 12 of 50 episodes (11 completed) when the machine ran out of memory
  on 2026-11-18 at about 00:57, and has to be repeated.
- **The closed-loop frames were not encoded like the training frames (found 2026-11-17).** `gen_sort_dataset.py`
  and `gen_dataset.py` store every frame as a JPEG file of quality 92, and the token caches for training and for
  all offline tests are computed from those files. `scripts/eval_sort.py` and `scripts/eval_policy.py` encoded the
  rendered image directly. Every closed-loop number above was measured that way; the offline numbers are not
  affected. Both scripts now take `--jpeg 92`, and `isaac_matched.sh` / `isaac_matched_rel.sh` repeat the stages
  with it (outputs with the suffix `_jpeg`). How it was found, and what it costs:
  - The two episodes that `sort_m10_s0` did not start are not caused by the arm pose: after `go_home()` the arm is
    0.11 degrees from home, the same as after a reset (`scripts/first_frame_probe.py`,
    `runs/first_frame_probe_seed100.json`), and the first decision changes anyway.
  - The renderer is not deterministic. Two renders of one frame with every object at the same position (0.00 mm)
    differ by 1.3 grey levels on average (0.23% of the pixels by more than 24), along the edges of objects and
    shadows; the cosine of their frozen tokens is 0.973 (overhead). The JPEG round trip changes the tokens as
    much: 0.972 between a frame and its compressed version (`scripts/render_noise_probe.py`).
  - Probe (`isaac_render_noise.sh`, `runs/render_noise_probe_seed100_p6_jpeg.json`, `figs/tables.py sortrender`,
    `sortframes`): 100 pairs rendered six times each as the datasets render them, nothing executed, seven models
    decide on every frame with both encodings. An episode is right if every frame before the last goes on with a
    pick of an object still to sort and the last frame stops (the bin is not judged). Share of the 600 renderings
    right, as rendered -> compressed: last model 0.73 -> 0.78, + stay pointer 0.82 -> 0.89, + loss on the match
    0.86 -> 0.94 (seed 1: 0.86 -> 0.93; 2146 pairs: 0.90 -> 0.94), + abstention samples 0.85 -> 0.92, gate x3
    0.93 -> 0.96. The gain is 3.5 to 7 points for every model of this run (95% bootstrap intervals over the pairs
    exclude 0), and the compressed numbers are the offline level (0.94 for the model with the loss on the match).
  - Second run of the probe with eight further models (`isaac_render_noise_tag.sh b ...`,
    `runs/render_noise_probe_seed100_p6_jpeg_b.json`; the same 100 pairs, rendered anew). As rendered ->
    compressed: P+G 0.58 -> 0.60 (+0.03, interval -0.01 to 0.06), +D+R 0.63 -> 0.62 (-0.00, -0.04 to 0.03), last
    model seed 1 0.69 -> 0.73 (+0.04, -0.01 to 0.08), seed 2 0.73 -> 0.74 (+0.01, -0.03 to 0.05), last model with
    2146 pairs 0.76 -> 0.83 (+0.07, 0.03 to 0.12), + stay pointer seed 1 0.82 -> 0.88 (+0.06, 0.03 to 0.09) and
    with 2146 pairs 0.85 -> 0.90 (+0.05, 0.02 to 0.09), abstention with kept index 0.90 -> 0.92 (+0.03, -0.00 to
    0.06). So over the fifteen models: 3 to 7 points for the nine with the stay pointer, nothing to 7 for the six
    before it, and nothing measurable for the two earliest, whose errors are of another kind (they go on after the
    last object in 85 and 108 of 600 renderings as rendered and in 92 and 117 compressed; each of the other
    thirteen models has fewer such renderings compressed). `figs/tables.py sortframes` prints all fifteen rows.
  - Test-retest: with frames as rendered, two renders of a pair give another outcome in 0.09 to 0.13 of the pairs;
    compressed, in 0.04 to 0.07 for the models with the loss on the match (0.13 -> 0.06 for `sort_m8_s0`). The
    stop logit of one frame has a standard deviation of 1.5 between renders (2.5 for last frames). Two seeds
    deviate together (correlation 0.87), so comparisons on the same frames (all offline tests) are not affected,
    but two closed-loop runs each draw their own renders.
  - Stops in a first frame over the thirteen models from the last model on: 85 renderings as rendered, 23
    compressed; the two earliest models have none. `sort_m12_s0` (abstention with kept index): 8 as rendered (of 6
    pairs), 1 compressed, like the models without the abstention samples in the same run (1 to 7 as rendered).
  - Stops in a first frame, of 600 renderings: `sort_m10_s0` 17 as rendered and 8 compressed; the two seeds
    without the abstention samples 6 and 8 as rendered, 1 and 4 compressed. The two closed-loop episodes that
    `sort_m10_s0` did not start are of this kind.
  - The mean of the tokens of three renders per frame helps a little more: 0.95 for `sort_m8_s0` with compressed
    frames (0.89 with frames as rendered).
  - Closed loop repeated with compressed frames, same 50 episodes (`figs/tables.py sortmatched`): `sort_m8_s0`
    44 (was 42; 3 gained, 1 lost, p = 0.63; failures: 5 toppled cylinders, 1 object moved that had to stay; 44 of the
    46 episodes that the scripted executor completes with the true decisions), `sort_m7_s0` 41 (was 37; 6 gained,
    2 lost, p = 0.29; an object that had to stay is moved in 4 episodes instead of 8), `sort_m4_s0` 31 (was 35;
    1 gained, 5 lost, p = 0.22), `sort_m10_s0` 43 (was 38; 7 gained, 2 lost, p = 0.18; level with `sort_m8_s0`,
    2 episodes against 3). Fifty episodes separate none of them from its first run (together 17 gained, 10
    lost), but they separate the models: last model 31, with the stay pointer 41 (11 episodes only the later model,
    1 only the earlier, p = 0.006; first runs 37 against 35, p = 0.75), with the loss on the match as well 44 (13
    and 0 against the last model, p = 0.0002; 5 and 2 against the stay pointer alone, p = 0.45). The other
    repetitions are queued (one simulator at a time).
  - The abstention model `sort_m10_s0` with compressed frames starts and completes the two episodes it did not
    start (pairs 1 and 20). It does not start pair 36, which its first run completed, and that stop is its own: in
    the probe it stops in the first frame of pair 36 in 4 of 6 compressed renders (logits -4.2 to +4.4; the two
    seeds without the samples -4.4 to -7.4) and of pair 95 in 3 of 6; the seeds without the samples stop in at
    most one render of any pair, and the version with the kept index (`sort_m12_s0`) in one render of one pair.
  - With compressed frames the closed-loop frames are close to the probe's: where the robot has moved the same
    objects in the same order, the recorded stop logit differs from the mean of the probe's six renders by +0.16
    (first frames, n 150), +0.42 (frames in between, n 41, t = 2.1) and +0.29 (last frames, n 85) over the three
    models (`figs/tables.py sortmatchedlogits`); the SD between two renders is 1.2 to 2.5. A frame after a real
    pick and place is, for the stop decision, close to the teleported frame that training shows, perhaps a few
    tenths of a logit nearer to stopping.
  - Noise of a random direction on the tokens is more harmful than a second render of the same size
    (`icl/eval_token_noise.py`, `runs/sort_m8_s0/tokennoise.json`; offline, final model, 600 episodes, three draws).
    Two noisy versions of every token with the cosine of two renders (0.973: isotropic noise with 0.167 of the
    token's norm in each) give another outcome in 0.16 of the episodes, where two renders give 0.06 compressed and
    0.13 as rendered, and each noisy version is right in 496 to 508 episodes instead of 557 (0.83 to 0.85 instead
    of 0.93; a second compressed render costs nothing, the raw encoding 7 points). Taking the stored token as one
    render and its noisy version as the other (cosine 0.972 at a relative norm of 0.24): another outcome in 0.23,
    against 0.06 between two compressed renders and 0.11 between a render and its compressed version. So what a
    render or the JPEG round trip changes lies mostly in directions the model ignores, and the decisions have
    little margin against token changes in general (relative norm 0.05: another outcome in 0.03; 0.10: 0.06;
    0.15: 0.10). Training with such noise is an untested remedy. (The first version of this note, in commit
    a9f4678, compared two draws at a relative norm of 0.23 with two renders; the mutual cosine of those draws is
    0.95, not 0.975, so it overstated the difference.)
  - The relational task has the same fault and it costs little there (`scripts/rel_render_probe.py`,
    `isaac_rel_render.sh`, `runs/rel_render_probe_seed100.json`, `figs/tables.py relrender`): 200 pairs rendered
    three times, three seeds of the main model, decision right = right cylinder and goal within 2 cm. As rendered
    1723 of 1800 (0.957), compressed 1742 of 1800 (0.968), difference 0.011 (95% interval -0.004 to 0.026); per
    seed 0.960 -> 0.975, 0.947 -> 0.958, 0.965 -> 0.970. The goal is 0.05 cm more precise with compressed frames
    (median 0.62 against 0.68 cm). Both are 2 to 3 points below the 0.99 of the test split.
  - That gap is mostly the pairs, not the rendering path. The probe with seed 3 regenerates the 300 pairs of the
    test split exactly (checked against `data/rel_test/index.jsonl`) and renders them anew, twice
    (`runs/rel_render_probe_seed3.json`; `figs/tables.py relsplit` against the decisions on the stored frames,
    `icl/eval_rel_rows.py` -> `runs/<run>/eval_test_rows.json`). Stored frames 888 of 900 (0.987); new renders,
    compressed 1766 of 1800 (0.981; difference -0.006, interval -0.014 to 0.004), as rendered 1741 of 1800 (0.967;
    -0.019, -0.031 to -0.009). So fresh renders reproduce the stored frames once compressed, and with the same
    pipeline the 200 pairs of seed 100 give 0.968 where the 300 test pairs give 0.981. Over the 500 pairs of both
    runs the raw encoding costs 1.3 points (0.963 against 0.976, interval 0.004 to 0.021; 46 pairs better
    compressed, 20 worse, p = 0.002; `figs/tables.py relrenderpool`). `eval_policy.py --jpeg 92` exists
    (`isaac_matched_rel.sh`); the relational closed loop has not been repeated with it.
- What the models with the loss on the match still get wrong (`figs/tables.py sortallfail`, `sortstaygain`,
  `sortdiffrule`; `figs/probe_read_vs_runs.py`). The four runs fail much the same episodes: 527 of the 600 are right
  in all four and 18 wrong in all four; in 16 of these every run goes on after the last object and in 15 all pick
  the same object, a half match whose type the demonstration left on the table. The linear read of colour and size
  gets 591 of the 600 pairs right and 17 of these 18. In 20 to 27 of the 23 to 31 final frames in which a run goes on,
  the picked object matches a left demonstration object better than any moved one: the comparison is right and the
  gate, which then subtracts only the difference of the two matches, leaves the pick above the stop. On the same
  weights, the gate multiplied by 2 at evaluation (`icl.eval_stay_gain`, gain chosen on validation over the four
  runs) gives 566, 570, 571 and 559 of 600 against 557, 559, 562 and 558 (models with the stay pointer alone: 545,
  552 and 551 against 516, 542 and 544), and a decision on the difference of the two matches alone (objects'
  patches from the records, threshold per run on validation, bin not judged) 569, 570, 573 and 574, with 144 or 145
  of the 150 held-out-rule episodes against 136 to 138. `--stay-gain g` sets the factor in training
  (`icl.train_sort`) or at evaluation (`icl.eval_sort_ckpt`, `scripts/eval_sort.py`). Trained with the factor 3
  (`sort_m11_s0`, 1082 pairs, seed 0) the model gets 563 of 600 (426 of 450 and 137 of 150), against 557 and 559
  for the two seeds trained with the factor 1 (17 gained, 11 lost against the first, p = 0.34; last stop missing in
  23 episodes instead of 31 and 33, early stop in 10 instead of 8 and 7). The network adapts to the factor: with
  the factor 1 at evaluation it gets 503 and with 4 it gets 568, and the decision on the difference gets 575 on its
  weights (p = 0.008 against the model). Without a demonstration it stops in none of the 1722 frames.
- A pick on the difference of the two matches (variant M in the report; `--diff-match` of `icl.train_sort`, needs
  `--stay-pointer`): the match score of a query patch is m - s instead of m + log sigmoid(m - s). `sort_m13_s0`
  (options and seed of `sort_m8_s0`) gets 574 of 600 (433/450, Wilson 0.94-0.98; 141/150 with held-out rules)
  against 557 (24 gained, 7 lost, exact McNemar p = 0.003), 559 for `sort_m8_s1` (p = 0.02) and 563 with the gate
  x3 (`sort_m11_s0`, p = 0.07). Last stop missing in 15 episodes instead of 31, early stop in 9 instead of 8; the
  match is hardly better (best-scoring demonstration object of the query object's type 0.978 of 2308 against
  0.974, `sorttypematch`). The decision on the difference on its weights gets 571 (6 gained, 9 lost, p = 0.61), so
  the model now uses what the two matches hold; of the 18 episodes failed by all four K+T runs it gets 6 right
  (`sortallfail` with the five runs); in the 15 final frames where it goes on with a left object, that object
  matches a moved demonstration object better in 8. A checkpoint trained with the option holds the buffer
  `diff_match_on`, so code that builds the model without the option refuses to load it. `sort_m13_s1` (options and
  seed of `sort_m8_s1`): 576 of 600 (434/450, 142/150) against 559 (26 gained, 9 lost, p = 0.006); last stop
  missing in 12 instead of 33, early stop 9 instead of 7; type match 0.977 against 0.973; the decision on the
  difference on its weights 568 (p = 0.08). The two seeds differ in 18 episodes (10 against 8); 7 of the 18
  episodes failed by all four K+T runs are right with at least one of them (`sortallfail` with the six runs).
  On the 2146 pairs, `sort_m13_3k_s0` (options and seed of `sort_m8_3k_s0`): 578 of 600 (437/450, Wilson
  0.95-0.98; 141/150) against 562 (22 gained, 6 lost, p = 0.004) and 558 for `sort_m8_3k_s1`; last stop missing
  in 12 instead of 26, early stop 8 as before; type match 0.987 against 0.979; the decision on the difference on
  its weights 580 (p = 0.80). `sort_m13_3k_s1` (seed 1): 576 of 600 (432/450, 144/150) against 558 (26 gained, 8
  lost, p = 0.003); last stop missing in 12 instead of 23, early stop 12 instead of 16; the decision on the
  difference 581 (p = 0.23); of its 12 final frames that go on with a left object, 11 pick an object that matches
  a moved demonstration object better. With M the larger set adds nothing measurable (578, 576 against 574, 576).
  Of the 18 episodes failed by all four K+T runs, 11 are right with at least one of the four M runs; 9 episodes are
  failed by all four M runs. Without a demonstration the M runs get 22, 41, 47 and 48 of 600 episodes right; with
  `--abstain-no-step` (`icl.eval_sort_ckpt ... --name <split>_abstain`, `tables.py sortabstain`) all four stop in
  every frame without a demonstration (0 of 600 right) and no episode with a demonstration changes. Not run in
  closed loop (simulator).
- Training with noise on the tokens (`--token-noise 0.24` of `icl.train_sort`: in training, every token of every
  frame gets noise of a random direction with 0.24 of its norm, cosine 0.973 with the token, as two renders of a
  frame; runs `sort_m13n_s0/s1`, options of `sort_m13_s0/s1`, 1082 pairs; `figs/tables.py sorttokennoise
  sort_m13_s0,sort_m13_s1 sort_m13n_s0,sort_m13n_s1`, `sortnew`, `sortcompare`). On the stored frames: 561 and 541
  of the 600 episodes of the four splits, against 574 and 576 without the noise (60 right only without, 12 only
  with, p = 8e-9); early stops 35 against 18, missing last stops 48 against 27, wrong pick or goal 26 against 7,
  right without a demonstration 0.09 against 0.05. Under isotropic noise (`icl.eval_token_noise`, 3 draws): at 0.167
  (two noisy versions at the cosine of two renders) two draws differ in 0.07 of the episodes against 0.13 and the
  episodes right per draw are 542 and 531 against 528 and 536 (level); at 0.24, 0.13 against 0.23 and 0.27, and 519
  and 511 right against 457 and 475. Halves the flips, costs accuracy on clean tokens, no net gain offline. The
  render probe of these models (the real test) needs the simulator.
- A demonstration without a step. Without a demonstration the models with the stay pointer act (they pick an object
  in 516 to 600 of the 600 first frames, the last model in 154 and 106). `--abstain-no-step` of `icl.eval_sort_ckpt` and
  `scripts/eval_sort.py` sets the match of a demonstration without a step to that of an empty set, so nothing is
  picked: 0 of 600 episodes right without a demonstration, no decision with a demonstration changes
  (`figs/tables.py sortabstain`), and in closed loop the robot moves nothing in 30 of 30 episodes
  (`runs/sort_m7_3k_s0/eval_sort_nodemo_abstain_seed200.json`). A rule, not something learned.
- Closed-loop sorting (`scripts/eval_sort.py`, 50 episodes, scripted ceiling 46): 22 completed with P + G (13 with an
  object in the wrong bin), 29 with D + R (no wrong bin), 35 with all six changes. With the pointer to the left
  objects as well: 37 (1082 pairs) and 38 (2146 pairs), against 35 and 29 without it at the two sizes (75 against 64
  of 100; 16 episodes gained, 5 lost, p = 0.03). Rule switch, the same scene executed under two demonstrated rules:
  both executions right in 7, 12, 24 and 31 of 50 pairs for the four models, and in 35 with the loss on the match as
  well (1082 pairs; 82 of the 100 executions against 68 for the last model, p = 0.02). Without a demonstration the
  last model completes nothing (0 of 30, it moves nothing in 19); the model with the pointer to the left objects
  moves one object and completes 5 of 30.
- A demonstration that the scripted expert really executed under physics serves at least as well as a rendered
  one: 46 against 45 of 50 relational tasks, 38 against 31 of 50 sorting episodes over two seeds
  (`figs/tables.py physdemo`, `sortphysdemo`).
