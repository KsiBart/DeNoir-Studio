"""mlx_video_compare.py REF.mp4 OTHER.mp4 [...] --sheet SHEET.jpg: PSNR and SSIM per frame of each clip against REF
(mean and minimum over all frames), the audio's correlation and level difference, and a contact sheet (rows: clips,
columns: frames 0 / 30 / 60 / 90 / 120). docs/MLX_VIDEO.md."""

import argparse
import json

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw


def read(path):
    frames, audio = [], []
    with av.open(path) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    with av.open(path) as c:
        if c.streams.audio:
            for f in c.decode(audio=0):
                audio.append(f.to_ndarray().mean(0))
    return frames, (np.concatenate(audio) if audio else np.zeros(1))


def psnr(a, b):
    mse = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return 99.0 if mse == 0 else 10 * np.log10(255**2 / mse)


def ssim(a, b):
    """SSIM on luma, Gaussian window 11 / sigma 1.5 (Wang et al. 2004)."""
    a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, cab = blur(a * a) - ma**2, blur(b * b) - mb**2, blur(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))).mean())


p = argparse.ArgumentParser()
p.add_argument("clips", nargs="+")
p.add_argument("--sheet")
p.add_argument("--labels")
a = p.parse_args()
ref, ref_audio = read(a.clips[0])
labels = a.labels.split(",") if a.labels else a.clips
rows = [(labels[0], ref)]
for path, label in zip(a.clips[1:], labels[1:]):
    fr, au = read(path)
    n = min(len(fr), len(ref))
    ps = [psnr(ref[i], fr[i]) for i in range(n)]
    ss = [ssim(ref[i], fr[i]) for i in range(n)]
    m = min(len(au), len(ref_audio))
    corr = float(np.corrcoef(ref_audio[:m], au[:m])[0, 1]) if m > 1 else None
    db = float(20 * np.log10((np.sqrt((au**2).mean()) + 1e-9) / (np.sqrt((ref_audio**2).mean()) + 1e-9)))
    print(json.dumps({"clip": label, "frames": n, "psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(float(np.min(ps)), 2),
                      "ssim_mean": round(float(np.mean(ss)), 4), "ssim_min": round(float(np.min(ss)), 4),
                      "audio_corr": None if corr is None else round(corr, 3), "audio_level_db": round(db, 2)}), flush=True)
    rows.append((label, fr))
if a.sheet:
    idx = [0, 30, 60, 90, 120]
    h, w = ref[0].shape[:2]
    tw, th, lw = 320, int(320 * h / w), 150
    sheet = Image.new("RGB", (lw + tw * len(idx), th * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, fr) in enumerate(rows):
        d.text((6, r * th + th // 2 - 6), label, fill="black")
        for k, i in enumerate(idx):
            if i < len(fr):
                sheet.paste(Image.fromarray(fr[i]).resize((tw, th)), (lw + k * tw, r * th))
    sheet.save(a.sheet, quality=85)
