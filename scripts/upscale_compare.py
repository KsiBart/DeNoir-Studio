"""upscale_compare.py --sheet SHEET.jpg REF.png:OTHER.png[:LABEL] ...: PSNR and SSIM of each upscale against its
reference (the full path, same input and seed), the error inside the DiT tiles' overlaps against the rest (a seam
shows up as more error there), and a contact sheet: per pair the whole picture, a 100 % crop where four tiles meet, and
the difference ×8. docs/LOW_MEMORY.md ("SeedVR2 on 16 GB"). Not part of the app."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent))
from atelier.engines.mlx_upscale import DIT_OVERLAP, DIT_TILE, tile_starts  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("pairs", nargs="+")
p.add_argument("--sheet", required=True)
a = p.parse_args()


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if mse == 0 else 10 * np.log10(255**2 / mse)


def ssim(a, b):
    """SSIM on luma, Gaussian window 11 / sigma 1.5 (as mlx_video_compare.py)."""
    a, b = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64) for x in (a, b))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


def latent_starts(size: int) -> list[int]:
    return tile_starts(-(-size // 16) * 2)  # the latent of a side padded to 16 px, as SeedVR2 does


def overlaps(size: int) -> np.ndarray:
    """Pixels (along one side) where neighbouring DiT tiles overlap."""
    band = np.zeros(size, bool)
    starts = latent_starts(size)
    for s, nxt in zip(starts, starts[1:]):
        band[nxt * 8:(s + DIT_TILE) * 8] = True
    return band


rows, results, cell = [], [], 400
for pair in a.pairs:
    ref_path, other_path, *label = pair.split(":")
    ref, other = (np.asarray(Image.open(f).convert("RGB")) for f in (ref_path, other_path))
    h, w = min(ref.shape[0], other.shape[0]), min(ref.shape[1], other.shape[1])  # the model rounds sizes alike
    ref, other = ref[:h, :w], other[:h, :w]
    err = np.abs(ref.astype(np.int16) - other.astype(np.int16)).mean(2)
    seam = overlaps(h)[:, None] | overlaps(w)[None, :]
    r = {"pair": label[0] if label else Path(other_path).stem, "size": [w, h], "psnr_db": round(psnr(ref, other), 2),
         "ssim": round(ssim(ref, other), 4), "err_in_overlaps": round(float(err[seam].mean()), 3) if seam.any() else None,
         "err_elsewhere": round(float(err[~seam].mean()), 3)}
    results.append(r)
    print(json.dumps(r), flush=True)
    meets = lambda n: [(s + DIT_OVERLAP // 2) * 8 for s in latent_starts(n)[1:]] or [n // 2]  # noqa: E731
    # where four tiles meet, on the most detailed spot (a seam shows on texture, not on sky)
    cy, cx = max(((y, x) for y in meets(h) for x in meets(w)),
                 key=lambda c: ref[max(0, c[0] - 64):c[0] + 64, max(0, c[1] - 64):c[1] + 64].std())
    box = (max(0, cx - cell // 2), max(0, cy - cell // 2), max(0, cx - cell // 2) + cell, max(0, cy - cell // 2) + cell)
    whole = lambda x: Image.fromarray(x).resize((cell * w // max(w, h), cell * h // max(w, h)), Image.LANCZOS)  # noqa: E731
    diff = Image.fromarray(np.clip(err * 8, 0, 255).astype(np.uint8)).resize(whole(ref).size, Image.BOX)
    rows.append((r, [whole(ref), Image.fromarray(ref).crop(box), whole(other), Image.fromarray(other).crop(box), diff]))

pad, head = 8, 22
sheet = Image.new("RGB", (5 * (cell + pad) + pad, len(rows) * (cell + head + pad) + pad), (24, 24, 24))
d = ImageDraw.Draw(sheet)
for i, (r, cells) in enumerate(rows):
    y = pad + i * (cell + head + pad)
    d.text((pad, y + 4), f"{r['pair']}  {r['size'][0]}x{r['size'][1]}  {r['psnr_db']} dB  SSIM {r['ssim']}  · columns: "
           "reference, its 100% crop where tiles meet, tiled, same crop, difference x8", fill=(230, 230, 230))
    for j, im in enumerate(cells):
        sheet.paste(im, (pad + j * (cell + pad), y + head))
sheet.save(a.sheet, quality=86)
print("RESULT " + json.dumps(results))
