"""Figures and videos for the team: Language-Table demonstrations -> our scene -> frozen policy in one shared scene.
Inputs: out/lt_s0_k<k>/ (Language-Table frames, blobs), records/lt_s0_k<k>_annot.json, out/lt_s0_k<k>_shared_vid.json and
its video_* frame folders (replay_record.py --video). Outputs in share/.
  python3 -I share_media.py [figures] [videos]      (default both; k = 36 103 24)
"""
import importlib.util, json, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "share"; (OUT / "videos").mkdir(parents=True, exist_ok=True)
KS = [36, 103, 24]
def F(size, bold=False):
    """DejaVu Sans from matplotlib if installed, else PIL's default font."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)
    except Exception:
        return ImageFont.load_default(size)
spec = importlib.util.spec_from_file_location("cam", HERE.parent / "openarm_isaac/train/icl/camera.py")
cam = importlib.util.module_from_spec(spec); spec.loader.exec_module(cam)
CAM = cam.ExternalCamera()
AXES = {"left": (0, 1), "right": (0, -1), "front": (-1, 0), "behind": (1, 0)}
FIRST = 6   # first sim frame used in figures: frame 0 (right after loading a scene) can still show a faint trace of the previous scene
GREEN, RED, INK, ARROW = (20, 140, 40), (200, 30, 30), (20, 20, 20), (255, 0, 200)


def load(k):
    res = json.loads((HERE / f"out/lt_s0_k{k}_shared_vid.json").read_text())
    rec = res["record"]; ann = json.loads((HERE / f"records/lt_s0_k{k}_annot.json").read_text())
    blobs = {fr: json.loads((HERE / f"out/lt_s0_k{k}/blobs_f{fr:03d}.json").read_text()) for fr in {ann["start_frame"], ann["end_frame"]}}
    px = lambda spec, fr: blobs[fr][spec]["px"] if isinstance(spec, int) else spec
    o = ann["objects"][ann["target"]]
    ex = res["execution_used"]

    def outcome(r):
        col = ex["objects"][r["picked"]]["colour"]
        off = np.asarray(r["pred_goal"]) - np.asarray(ex["objects"]["cup"]["xy"])
        rel = max(AXES, key=lambda a: float(np.dot(off, AXES[a])))
        return {"colour": col, "relation": rel, "ok": r["verdict"]["success"], "from": ex["objects"][r["picked"]]["xy"], "to": r["pred_goal"]}
    lt_frames = sorted((HERE / f"out/lt_s0_k{k}").glob("f[0-9][0-9][0-9].jpg"))
    vd = HERE / f"out/lt_s0_k{k}_shared_vid"
    return {"k": k, "instruction": rec["source"]["instruction"], "colour": rec["demo"]["objects"]["cyl0"]["colour"],
            "relation": rec["demo"]["relation"], "demo_from": rec["demo"]["objects"]["cyl0"]["xy"], "demo_to": rec["demo"]["goal_xy"],
            "lt_from": px(o["start"], ann["start_frame"]), "lt_to": px(o["end"], ann["end_frame"]), "lt_frames": lt_frames,
            "demo_frames": sorted((vd / "video_physics_demo_demo").glob("f*.jpg")), "exec_frames": sorted((vd / "video_physics_demo_exec").glob("f*.jpg")),
            "nodemo_frames": sorted((vd / "video_no_demo_exec").glob("f*.jpg")),
            "exec": outcome(res["results"]["physics_demo"]), "nodemo": outcome(res["results"]["no_demo"]), "objects": ex["objects"]}


def proj(xy, z=cam.TABLE_Z + 0.025):
    return CAM.project(np.array([xy[0], xy[1], z]))


# crop of the 448x448 overhead render to where the objects are (world x 0.06-0.46, |y| <= 0.46)
_c = np.array([proj((x, y), cam.TABLE_Z) for x in (0.06, 0.46) for y in (-0.46, 0.46)])
CROP = (int(max(0, _c[:, 0].min())), int(max(0, _c[:, 1].min())), int(min(448, _c[:, 0].max())), int(min(448, _c[:, 1].max())))


def sim_tile(path, h, arrow=None, labels=None):
    im = Image.open(path).convert("RGB").crop(CROP); s = h / im.height
    im = im.resize((int(im.width * s), h), Image.LANCZOS)
    tr = lambda uv: ((uv[0] - CROP[0]) * s, (uv[1] - CROP[1]) * s)
    d = ImageDraw.Draw(im)
    if arrow:
        draw_arrow(d, tr(proj(arrow[0])), tr(proj(arrow[1])), w=max(3, h // 70))
    for txt, xy in (labels or []):
        u, v = tr(proj(xy, cam.TABLE_Z + 0.08)); f = F(max(12, h // 18), True)
        d.text((u, v - h // 14), txt, font=f, fill=INK, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    return im


def lt_tile(path, h, arrow=None):
    im = Image.open(path).convert("RGB"); s = h / im.height
    im = im.resize((int(im.width * s), h), Image.LANCZOS)
    if arrow:
        draw_arrow(ImageDraw.Draw(im), (arrow[0][0] * s, arrow[0][1] * s), (arrow[1][0] * s, arrow[1][1] * s), w=max(3, h // 70))
    return im


def draw_arrow(d, a, b, w=4, col=ARROW):
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = b - a; n = np.linalg.norm(v)
    if n < 1:
        return
    u = v / n; p = np.array([-u[1], u[0]]); hl = 4 * w
    tip, base = b, b - u * hl
    for ww, cc in ((w + 3, (255, 255, 255)), (w, col)):
        d.line([tuple(a), tuple(base)], fill=cc, width=ww)
    d.polygon([tuple(tip), tuple(base + p * hl * 0.6), tuple(base - p * hl * 0.6)], fill=col, outline=(255, 255, 255))
    r = 2 * w; d.ellipse([a[0] - r, a[1] - r, a[0] + r, a[1] + r], outline=col, width=max(2, w // 2))


def mark(ok):
    return ("✓", GREEN) if ok else ("✗", RED)


def text_block(d, xy, lines, width):
    x, y = xy
    for txt, size, bold, col in lines:
        f = F(size, bold)
        words, line = txt.split(" "), ""
        for wd in words:
            t = (line + " " + wd).strip()
            if d.textlength(t, font=f) > width and line:
                d.text((x, y), line, font=f, fill=col); y += int(size * 1.3); line = wd
            else:
                line = t
        d.text((x, y), line, font=f, fill=col); y += int(size * 1.45)
    return y


def figure_compare(D):
    """Kept layout: first/last frames of the external video, of the transcribed demo, and of the execution."""
    h, gap, lw = 200, 6, 330
    rows = []
    for e in D:
        tiles = [lt_tile(e["lt_frames"][0], h), lt_tile(e["lt_frames"][-1], h), sim_tile(e["demo_frames"][FIRST], h), sim_tile(e["demo_frames"][-1], h),
                 sim_tile(e["exec_frames"][FIRST], h), sim_tile(e["exec_frames"][-1], h)]
        rows.append((e, tiles))
    widths = [t.width for t in rows[0][1]]
    W = lw + sum(widths) + gap * 7; head = 110
    H = head + (h + gap) * (len(rows) + 1) + 70
    m = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(m)
    d.text((12, 10), "One shared scene, three external demonstrations: the demonstration decides which cylinder the robot moves and where",
           font=F(24, True), fill=INK)
    x0 = lw + gap; groups = [("External video (Language-Table, real robot)", widths[0] + widths[1] + gap),
                              ("Transcribed demo, replayed in our scene", widths[2] + widths[3] + gap),
                              ("Robot after watching the demo (same scene every row)", widths[4] + widths[5] + gap)]
    for title, w in groups:
        d.rectangle([x0, 48, x0 + w - gap, 50], fill=(120, 120, 120))
        text_block(d, (x0 + 4, 54), [(title, 17, True, INK), ("first frame | last frame", 15, False, (90, 90, 90))], w - 10)
        x0 += w
    y = head
    for e, tiles in rows:
        mk, mc = mark(e["exec"]["ok"])
        text_block(d, (10, y + 4), [(f"k{e['k']}: “{e['instruction']}”", 15, False, (70, 70, 70)),
                                     (f"Demo: {e['colour']} → {e['relation']} of cup", 19, True, INK),
                                     (f"Robot: moves {e['exec']['colour']} → {e['exec']['relation']} {mk}", 19, True, mc)], lw - 20)
        x = lw + gap
        for i, t in enumerate(tiles):
            m.paste(t, (x, y)); x += t.width + gap + (gap if i % 2 else 0)
        y += h + gap
    e = D[0]; nd = e["nodemo"]
    text_block(d, (10, y + 4), [("Control: no demonstration", 19, True, INK),
                                 (f"Robot: moves {nd['colour']} → {nd['relation']}, whatever the task", 17, False, RED),
                                 ("(right only for k24: 1 of 3)", 15, False, (90, 90, 90))], lw - 20)
    x = lw + gap + widths[0] + widths[1] + widths[2] + widths[3] + 4 * gap + 2 * gap
    for p in (e["nodemo_frames"][FIRST], e["nodemo_frames"][-1]):
        t = sim_tile(p, h); m.paste(t, (x, y)); x += t.width + gap
    y += h + gap
    d.text((12, y + 8), "Policy: frozen gate_m1_ptr_s0 checkpoint, decides pick + goal from the demo frames; a scripted expert executes. "
           "Language-Table 'right' = robot's left, 'above' = towards the robot (our 'front').", font=F(15), fill=(70, 70, 70))
    m.save(OUT / "fig_compare_first_last.jpg", quality=92); print("wrote", OUT / "fig_compare_first_last.jpg")


def figure_story(D):
    """Redesign: per demo three panels with arrows (external video -> transcribed demo -> robot), plus the shared scene."""
    h, gap, lw = 260, 10, 360
    e0 = D[0]
    labels = [("cup", e0["objects"]["cup"]["xy"])] + [(o["colour"], o["xy"]) for n, o in e0["objects"].items() if o["kind"] == "cylinder"]
    top = [sim_tile(e0["exec_frames"][FIRST], h, labels=labels), sim_tile(e0["nodemo_frames"][-1], h, arrow=(e0["nodemo"]["from"], e0["nodemo"]["to"]))]
    rows = []
    for e in D:
        rows.append((e, [lt_tile(e["lt_frames"][-1], h, arrow=(e["lt_from"], e["lt_to"])),
                         sim_tile(e["demo_frames"][-1], h, arrow=(e["demo_from"], e["demo_to"])),
                         sim_tile(e["exec_frames"][-1], h, arrow=(e["exec"]["from"], e["exec"]["to"]))]))
    W = lw + sum(t.width for t in rows[0][1]) + gap * 4 + 30
    H = 70 + (h + 46) * (len(rows) + 1) + 60
    m = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(m)
    d.text((12, 12), "External demonstrations steer the frozen policy", font=F(30, True), fill=INK)
    y = 70
    # shared scene
    text_block(d, (12, y + 30), [("The test scene", 22, True, INK), ("one fixed scene, used for all three demos", 17, False, (70, 70, 70)),
                                  ("Without a demo the robot always does the same thing:", 17, False, (70, 70, 70)),
                                  (f"{e0['nodemo']['colour']} → {e0['nodemo']['relation']}  (right for 1 of 3 tasks)", 19, True, RED)], lw - 24)
    x = lw
    for t, cap in zip(top, ["shared test scene (start)", "no demo: robot's result"]):
        d.text((x, y + 2), cap, font=F(17, True), fill=INK); m.paste(t, (x, y + 26)); x += t.width + gap
    y += h + 46
    xs = [lw]; [xs.append(xs[-1] + t.width + gap + 15) for t in rows[0][1][:-1]]
    for i, cap in enumerate(["① External video (real robot), last frame", "② Transcribed demo in our scene", "③ Robot after watching ② (same test scene)"]):
        d.text((xs[i], y - 6), cap, font=F(17, True), fill=INK)
    y += 20
    for e, tiles in rows:
        mk, mc = mark(e["exec"]["ok"])
        text_block(d, (12, y + 20), [(f"“{e['instruction']}”", 16, False, (70, 70, 70)),
                                      (f"Demo: {e['colour']} → {e['relation']} of cup", 22, True, INK),
                                      (f"Robot: {e['exec']['colour']} → {e['exec']['relation']}  {mk}", 22, True, mc)], lw - 24)
        for i, t in enumerate(tiles):
            m.paste(t, (xs[i], y))
            if i < 2:
                d.text((xs[i] + t.width + 1, y + h // 2 - 16), "→", font=F(26, True), fill=(120, 120, 120))
        y += h + 26
    d.text((12, y + 4), "Arrows: the object that moves, from its start to its end. Language-Table 'right of' = robot's left; 'above' = towards the robot "
           "('front'). Our camera, like theirs, faces the robot.", font=F(15), fill=(70, 70, 70))
    m.save(OUT / "fig_story.jpg", quality=92); print("wrote", OUT / "fig_story.jpg")


# ---------------------------------------------------------------- videos
VW, VH, HEAD = 960, 600, 84


def frame_canvas(img, title, sub, sub_col=INK):
    c = Image.new("RGB", (VW, VH), (255, 255, 255)); d = ImageDraw.Draw(c)
    d.text((14, 10), title, font=F(24, True), fill=INK); d.text((14, 46), sub, font=F(20, True), fill=sub_col)
    s = min(VW / img.width, (VH - HEAD) / img.height); im = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    c.paste(im, ((VW - im.width) // 2, HEAD + (VH - HEAD - im.height) // 2)); return c


def card(lines):
    c = Image.new("RGB", (VW, VH), (255, 255, 255)); d = ImageDraw.Draw(c)
    text_block(d, (60, 180), lines, VW - 120); return c


def encode(frames_dir, out, fps=25):
    ff = HERE / "bin" / "ffmpeg"
    subprocess.run([str(ff), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "v%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)], check=True)
    print("wrote", out)


class Clip:
    def __init__(self, name):
        self.dir = OUT / "videos" / f".tmp_{name}"; shutil.rmtree(self.dir, ignore_errors=True); self.dir.mkdir(parents=True); self.n = 0

    def add(self, im, times=1):
        for _ in range(times):
            im.save(self.dir / f"v{self.n:05d}.jpg", quality=90); self.n += 1

    def done(self, out):
        encode(self.dir, out); shutil.rmtree(self.dir)


def video_example(e, clip):
    mk, mc = mark(e["exec"]["ok"])
    clip.add(card([(f"Example k{e['k']}", 34, True, INK), (f"External instruction: “{e['instruction']}”", 22, False, (70, 70, 70)),
                   (f"Demo for our robot: {e['colour']} cylinder → {e['relation']} of the cup", 24, True, INK),
                   ("1/3 external video  →  2/3 transcribed demo  →  3/3 robot in the shared test scene", 20, False, (70, 70, 70))]), 50)
    t1 = "1/3  External video (Language-Table, real robot)"
    for f in e["lt_frames"]:
        clip.add(frame_canvas(Image.open(f).convert("RGB"), t1, f"“{e['instruction']}”"), 5)   # source frames shown at 5 fps
    clip.add(frame_canvas(lt_tile(e["lt_frames"][-1], 360, arrow=(e["lt_from"], e["lt_to"])), t1, f"“{e['instruction']}”"), 30)
    t2 = "2/3  Transcribed into our scene (scripted expert replays the demo)"
    s2 = f"demo: {e['colour']} cylinder → {e['relation']} of the cup"
    for f in e["demo_frames"]:
        clip.add(frame_canvas(Image.open(f).convert("RGB"), t2, s2))
    clip.add(frame_canvas(Image.open(e["demo_frames"][-1]).convert("RGB"), t2, s2), 25)
    t3 = "3/3  Shared test scene: frozen policy watched 2/3, expert executes"
    s3 = f"robot moves {e['exec']['colour']} → {e['exec']['relation']} of the cup  {mk}"
    for f in e["exec_frames"]:
        clip.add(frame_canvas(Image.open(f).convert("RGB"), t3, s3, mc))
    clip.add(frame_canvas(Image.open(e["exec_frames"][-1]).convert("RGB"), t3, s3, mc), 40)


def video_nodemo(e, clip):
    nd = e["nodemo"]
    clip.add(card([("Control: no demonstration", 34, True, INK), ("Same shared test scene, the policy gets no demo.", 22, False, (70, 70, 70)),
                   (f"It moves {nd['colour']} → {nd['relation']} of the cup every time (right for 1 of the 3 tasks).", 24, True, RED)]), 50)
    for f in e["nodemo_frames"]:
        clip.add(frame_canvas(Image.open(f).convert("RGB"), "Control: no demonstration", f"robot moves {nd['colour']} → {nd['relation']}", RED))
    clip.add(frame_canvas(Image.open(e["nodemo_frames"][-1]).convert("RGB"), "Control: no demonstration", f"robot moves {nd['colour']} → {nd['relation']}", RED), 40)


def videos(D):
    for e in D:
        c = Clip(f"k{e['k']}"); video_example(e, c); c.done(OUT / "videos" / f"example_k{e['k']}_{e['colour']}_{e['relation']}.mp4")
    c = Clip("nodemo"); video_nodemo(D[0], c); c.done(OUT / "videos" / "control_no_demo.mp4")
    c = Clip("all")
    for e in D:
        video_example(e, c)
    video_nodemo(D[0], c); c.done(OUT / "videos" / "all_examples.mp4")
    for e in D:   # the raw external clip alone
        c = Clip(f"lt{e['k']}")
        for f in e["lt_frames"]:
            c.add(frame_canvas(Image.open(f).convert("RGB"), f"Language-Table episode (shard 0, k{e['k']})", f"“{e['instruction']}”"), 5)
        c.done(OUT / "videos" / f"external_k{e['k']}.mp4")


if __name__ == "__main__":
    what = sys.argv[1:] or ["figures", "videos"]
    D = [load(k) for k in KS]
    if "figures" in what:
        figure_compare(D); figure_story(D)
    if "videos" in what:
        videos(D)
