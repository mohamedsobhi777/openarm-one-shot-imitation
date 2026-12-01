# Phone demonstration for the retargeting PoC (one clip, ~5 min)

Goal: one human demonstration of **our** task ("put the red object to the left of the cup") recorded outside the
simulator, transcribed with `phone_transcribe.py` and replayed with `replay_record.py`.

Setup
- A table, one A4 sheet lying flat (landscape: long side pointing away from the "robot"), a white mug as the
  reference, a small red object (cube or bottle cap, <= 4 cm high) as the target, and one or two objects of other
  colours (blue, green, yellow) as distractors. Use colours of our scene: red, green, blue, yellow, purple, orange.
- Decide where the robot would stand: the "near" edge of the sheet faces the robot. "Left" means the robot's left.
- Keep everything within about 40 x 40 cm; objects at least 11 cm apart; the target should end about 13 cm from the
  mug (one hand-width), exactly to its left, not diagonal.

Recording
- Phone held still above the table (about 50-60 cm, looking down, a little tilted), whole sheet and all objects in
  view, landscape, no zoom. A tripod or a stack of books helps; the camera must not move during the clip.
- 2 s still at the start, pick the red object, place it to the robot's left of the mug, hand out of view, 2 s still.
- Optional second clip: same start layout, move the blue object instead (the object-swap test).
- No faces in the frame.

Upload: copy the clip(s) to `retarget_poc/sources/phone/` (VS Code: drag and drop into the explorer).
