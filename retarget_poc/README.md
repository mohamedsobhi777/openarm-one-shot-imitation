# Retargeting proof of concept: external demonstrations for the relational policy

Question: what is minimally missing to reproduce one **external** demonstration (someone else's video) in our Isaac
scene, and does the frozen policy then follow it? Answer and evidence: [`GAP_LIST.md`](GAP_LIST.md) (sections 7 and 8).

Short result: Language-Table (Google, real robot pushing blocks) contains our relation family ("block X left/right/
above/below block Y", ~23 % of its episodes). Three of its episodes, transcribed into scene records and re-rendered by
our simulator, steer the frozen `gate_m1_ptr_s0` policy: in one shared test scene it moves the demonstrated cylinder to
the demonstrated side 3/3 times (1/3 without a demonstration); in sampled scenes 6/6 (2/6 without).

## Route R1 (transcribe and re-render)

external clip -> scene record (`records/*.json`: objects, target, reference, goal) -> `replay_record.py` renders the demo
start/end frames in our scene -> frozen policy -> scripted expert executes -> judge.

| File | Role |
|---|---|
| `replay_record.py` | runs records through the policy (`--modes informative,physics_demo,no_demo`, optional `--video N` overhead frames) |
| `pick_exec_seed.py` | picks execution seeds whose goal lies inside the arm's box (box corners fail IK); no simulator |
| `lt_scan.py` | Language-Table TFRecord reader without TensorFlow: `index`, `filter` (relational instructions), `extract`, `grid` |
| `lt_calib.py` | per-episode board homography, checked against the robot's effector positions |
| `lt_transcribe.py` | colour blobs -> Language-Table positions -> our record (cup reference, 13 cm offset, layout fitted to our boxes) |
| `lt_plot.py`, `share_media.py` | top-view check of a transcription; figures and videos for the team |
| `phone_transcribe.py`, `RECORDING_GUIDE.md` | the same for a self-recorded phone clip (A4 sheet homography); not used yet |
| `rh20t_triangulate.py` | RH20T multi-view triangulation (section 6 of the gap list) |
| `tools/fetch_gcs.sh` | parallel range download of a public GCS object |
| `records/` | hand-written, Language-Table and RH20T records / annotations |
| `results/` | replay results (JSON) and the instruction filter list |

## Reproduce

```bash
# from the repo root, Isaac env as in SETUP.md
D=retarget_poc/sources/language_table; mkdir -p $D
bash retarget_poc/tools/fetch_gcs.sh gresearch/robotics/language_table/0.1.0/language_table-train.tfrecord-00000-of-01024 $D/lt010_00000.tfrecord all
cd retarget_poc
python3 -I lt_scan.py index sources/language_table/lt010_00000.tfrecord --out sources/language_table/lt010_00000.index.jsonl
python3 -I lt_scan.py filter sources/language_table/lt010_00000.index.jsonl
python3 -I lt_scan.py extract sources/language_table/lt010_00000.tfrecord sources/language_table/lt010_00000.index.jsonl 36 out/lt_s0_k36
python3 -I lt_calib.py out/lt_s0_k36
python3 -I lt_transcribe.py blobs out/lt_s0_k36 0; python3 -I lt_transcribe.py blobs out/lt_s0_k36 16
python3 -I lt_transcribe.py record out/lt_s0_k36 records/lt_s0_k36_annot.json --out records/lt_s0_k36.json
cd ..
openarm_isaac/run_isaac.sh retarget_poc/replay_record.py openarm_isaac/runs/gate_m1_ptr_s0/best.pt \
    retarget_poc/records/lt_s0_k36_shared.json --modes informative,physics_demo,no_demo
```

Not in git (stay local, see `.gitignore`): downloaded data (`sources/`), extracted frames, renders and videos (`out/`,
`share/`), logs. RH20T frames show volunteers and must not be published.
