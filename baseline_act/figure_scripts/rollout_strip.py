"""Strip of rollout frames for one captured episode: front row and wrist row at chosen steps.
Usage: python rollout_strip.py CAPTURE_EP_DIR OUT_PNG "TITLE" step,step,... (use 'final' for the last saved frame)"""
import glob, os, sys
from PIL import Image, ImageDraw, ImageFont
d, out, title, steps = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(",")
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30); small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 54)
W, H, gap, left = 480, 360, 8, 0
top = 130 if title else 74
def path(cam, st):
    if st == "final":
        return glob.glob(os.path.join(d, f"{cam}_*_final.jpg"))[0]
    return os.path.join(d, f"{cam}_{int(st):05d}.jpg")
n = len(steps)
canvas = Image.new("RGB", (left + n * W + (n - 1) * gap, top + 2 * H + gap), "white")
dr = ImageDraw.Draw(canvas)
if title: dr.text((0, 4), title, fill="#191919", font=font)
for j, st in enumerate(steps):
    x = left + j * (W + gap)
    p = path("front", st)
    step_no = int(os.path.basename(p).split("_")[1].split(".")[0])
    dr.text((x, top - 66), f"{step_no / 60:.1f} s", fill="#444444", font=small)
    for r, cam in enumerate(("front", "wrist")):
        canvas.paste(Image.open(path(cam, st)).convert("RGB").resize((W, H), Image.LANCZOS), (x, top + r * (H + gap)))
canvas.save(out); print("saved", out, canvas.size)
