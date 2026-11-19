"""Top view (robot at the bottom, +x up, +y to the left) of a Language-Table layout and its transcribed record.
  python3 -I lt_plot.py records/lt_s0_k36.json out/lt_s0_k36/start_end.jpg out/lt_s0_k36_layout.jpg"""
import json, sys
from PIL import Image, ImageDraw

rec = json.load(open(sys.argv[1])); strip = Image.open(sys.argv[2]); out = sys.argv[3]
COL = {"red": (220, 40, 40), "green": (40, 170, 60), "blue": (40, 90, 220), "yellow": (230, 190, 30), "purple": (150, 60, 190),
       "orange": (240, 130, 30), "white": (240, 240, 240)}
S, W, Hh = 700, 460, 420   # px per metre, panel size


def panel(title, xr, yr, items, arrows, boxes=(), S=S):
    im = Image.new("RGB", (W, Hh), (250, 250, 245)); d = ImageDraw.Draw(im)
    to = lambda x, y: (W / 2 - (y - sum(yr) / 2) * S, Hh - 30 - (x - xr[0]) * S)
    for (x0, x1), (y0, y1) in boxes:
        d.rectangle([to(x1, y1), to(x0, y0)], outline=(150, 150, 150))
    for name, col, (x, y), r in items:
        u, v = to(x, y); d.ellipse([u - r, v - r, u + r, v + r], fill=COL[col], outline=(0, 0, 0)); d.text((u + r + 2, v - 6), name, fill=(0, 0, 0))
    for (a, b) in arrows:
        d.line([to(*a), to(*b)], fill=(0, 0, 0), width=2); u, v = to(*b); d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(0, 0, 0), width=2)
    d.text((6, 6), title, fill=(0, 0, 0)); d.text((6, Hh - 16), "robot side (x small) at the bottom; +y = robot's left = image right", fill=(90, 90, 90))
    return im


src = rec["source"]; lt = src["lt_positions_m"]; names = src["names"]
tgt = [n for n, v in names.items() if v == "cyl0"][0]
items = [(n, n.split()[0], tuple(p["start"]), 7) for n, p in lt.items()]
a = panel(f"Language-Table k{src['episode']} (metres, board frame)", (0.15, 0.6), (-0.3, 0.3), items, [(tuple(lt[tgt]["start"]), tuple(lt[tgt]["end"]))],
          boxes=[((0.15, 0.6), (-0.3048, 0.3048))])
demo = rec["demo"]
items = [(k, o["colour"], tuple(o["xy"]), 9 if o["kind"] == "cup" else 7) for k, o in demo["objects"].items()]
b = panel(f"record: '{demo['relation']}' of the cup (layout x{src['layout_scale']:.2f})", (0.05, 0.6), (-0.42, 0.42), items,
          [(tuple(demo["objects"]["cyl0"]["xy"]), tuple(demo["goal_xy"]))], boxes=[((0.16, 0.36), (0.04, 0.40)), ((0.16, 0.36), (-0.40, -0.04))], S=520)
sw = strip.resize((2 * W + 10, int(strip.height * (2 * W + 10) / strip.width)))
m = Image.new("RGB", (2 * W + 10, Hh + sw.height + 24), (255, 255, 255)); m.paste(sw, (0, 0)); m.paste(a, (0, sw.height + 4)); m.paste(b, (W + 10, sw.height + 4))
ImageDraw.Draw(m).text((6, Hh + sw.height + 8), f"'{src['instruction']}' -> {demo['relation']} ({src['offset_angle_deg']} deg off axis); moved {src['relocated_distractors_m']}; recoloured {src['recoloured']}", fill=(0, 0, 0))
m.save(out, quality=90); print("wrote", out)
