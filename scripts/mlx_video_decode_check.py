"""MLX decoders vs the app's torch decoders on the same latents (docs/MLX_VIDEO.md, "Step 2 · decode"). Not part of
the app. One phase per process, so each peak is that phase's own; GPU phases through
SCRIPT=mlx_video_decode_check.py scripts/mlx_video_run.sh <phase> <peak_gb> [--secs 15].

  prep     torch: latents from a clip the app made (VAE + audio VAE encoders): 5 s and 15 s at 1280x704, 5 s at 640x352
  torch    torch: the app's decode (tiled, framewise), audio VAE + vocoder, upsampler; outputs kept for compare
  mlx      MLX:   the same through engines/mlx_video/decode.py, frames streamed into an MP4 with diffusers' encode_video
  compare  CPU:   PSNR / SSIM per frame, waveform SNR + loudness (ffmpeg ebur128) also against a float32 CPU
                  reference of the audio, upsampler cosine

  mlx_video_decode_check.py PHASE [--secs 5|15] [--dir DIR] [--clip CLIP.mp4]
"""

import argparse
import ctypes
import gc
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from atelier import config  # noqa: F401  (sets HF_HUB_CACHE before huggingface_hub is imported)

GB = 2**30
p = argparse.ArgumentParser()
p.add_argument("phase", choices=["prep", "torch", "mlx", "compare"])
p.add_argument("--secs", type=int, default=5)
p.add_argument("--dir", default="/private/tmp/claude-501/s/519315766206/scratchpad/mlxv-decode")
p.add_argument("--clip", default="/private/tmp/claude-501/s/519315766206/scratchpad/mlxv/out/t-full.mp4")
a = p.parse_args()
D = Path(a.dir)
D.mkdir(parents=True, exist_ok=True)


def footprint():
    buf = (ctypes.c_uint64 * 64)()
    ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(psutil.Process().pid, 2, buf)
    return buf[9]  # ri_phys_footprint: Activity Monitor's "Memory"


class Meter:
    """Peak physical footprint per stage (sampled every 0.1 s) and stage times."""

    def __init__(self, mlx=None):
        self.mlx = mlx
        self.stage, self.peaks, self.times, self.t0 = "start", {}, {}, time.perf_counter()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), footprint())
            time.sleep(0.1)

    def mark(self, stage):
        mlx = self.mlx
        now = time.perf_counter()
        self.times[self.stage] = round(now - self.t0, 2)
        self.peaks[self.stage] = max(self.peaks.get(self.stage, 0), footprint())
        if mlx:
            self.times[self.stage + "_mlx_peak_gb"] = round(mlx.get_peak_memory() / GB, 2)
            mlx.reset_peak_memory()
        self.t0, self.stage = now, stage
        print(f"[stage] {stage} {footprint() / GB:.2f} GB", flush=True)

    def report(self, name):
        self.mark("end")
        out = {"peak_gb": {k: round(v / GB, 2) for k, v in self.peaks.items()}, "s": self.times}
        print("RESULT " + json.dumps(out), flush=True)
        (D / f"{name}.json").write_text(json.dumps(out, indent=1))


def snapshot():
    from huggingface_hub import try_to_load_from_cache

    return Path(try_to_load_from_cache("Lightricks/LTX-2.5-Diffusers", "model_index.json")).parent


def frames_of(clip):
    import av

    with av.open(clip) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def wave_of(clip, rate):
    cmd = ["ffmpeg", "-v", "error", "-i", clip, "-ac", "2", "-ar", str(rate), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()


def dots(module):
    """A dot per decoder call: the run script's watchdog sees progress."""
    module.register_forward_hook(lambda *_: print(".", end="", flush=True))


def prep():
    import cv2
    import mlx.core as mx
    import torch
    from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video
    from atelier.engines.mlx_video.vendor.ltx_core_mlx.model.audio_vae.processor import AudioProcessor

    mx.set_default_device(mx.cpu)
    snap = snapshot()
    vae = AutoencoderKLLTX2Video.from_pretrained(snap / "vae", dtype=torch.bfloat16).to("mps").eval()
    vae.enable_tiling()
    vae.use_framewise_decoding = True  # also tiles the encoder in time
    avae = AutoencoderKLLTX2Audio.from_pretrained(snap / "audio_vae", dtype=torch.bfloat16).to("mps").eval()
    f5 = frames_of(a.clip)  # 121 frames, 1280x704: the 5 s torch clip of step 1 (fictional ferry scene)
    f15 = np.concatenate([f5, f5[::-1][1:], f5[1:]])  # 361 frames, there and back: a 15 s clip without a cut
    half = np.stack([cv2.resize(f, (640, 352), interpolation=cv2.INTER_AREA) for f in f5])  # stage 1 works at half size

    def enc(fr):
        x = torch.from_numpy(fr).permute(3, 0, 1, 2)[None].to("mps", torch.bfloat16) / 127.5 - 1
        with torch.inference_mode():
            return vae.encode(x).latent_dist.mode().cpu()  # raw latents = what the pipeline hands vae.decode

    out = {"v5": enc(f5), "v15": enc(f15), "half5": enc(half)}
    w5 = wave_of(a.clip, 16000)
    proc = AudioProcessor(sample_rate=16000, hop_length=avae.config.mel_hop_length, n_mels=avae.config.mel_bins)
    for name, w in (("a5", w5), ("a15", np.concatenate([w5, w5, w5], 1))):
        mel = torch.from_numpy(np.array(proc.waveform_to_mel(mx.array(w[None]))))
        with torch.inference_mode():
            out[name] = avae.encode(mel.to("mps", torch.bfloat16)).latent_dist.mode().cpu()
    torch.save(out, D / "latents.pt")
    print({k: tuple(v.shape) for k, v in out.items()})


def run_torch():
    import torch
    from diffusers import AutoencoderKLLTX2Audio, AutoencoderKLLTX2Video, LTX2LatentUpsamplerModel
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    lat = torch.load(D / "latents.pt")
    snap, s = snapshot(), a.secs
    m = Meter()
    m.mark("load")
    vae = AutoencoderKLLTX2Video.from_pretrained(snap / "vae", dtype=torch.bfloat16).to("mps").eval()
    vae.enable_tiling()  # as engines/ltx_video.py
    vae.use_framewise_decoding = True
    avae = AutoencoderKLLTX2Audio.from_pretrained(snap / "audio_vae", dtype=torch.bfloat16).to("mps").eval()
    voc = LTX2VocoderWithBWE.from_pretrained(snap / "vocoder", dtype=torch.bfloat16).to("mps").eval()
    up = LTX2LatentUpsamplerModel.from_pretrained(snap / "latent_upsampler", dtype=torch.bfloat16).to("mps").eval() if s == 5 else None
    dots(vae.decoder)
    torch.mps.synchronize()
    m.mark("video")
    with torch.inference_mode():
        video = vae.decode(lat[f"v{s}"].to("mps", torch.bfloat16), return_dict=False)[0]
        video = (video / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 3, 0).float().cpu().numpy()  # postprocess_video "np"
    px = np.lib.format.open_memmap(D / f"torch-v{s}.npy", "w+", np.uint8, video.shape)
    px[:] = (video * 255).round().astype(np.uint8)  # encode_video
    px.flush()
    del video, px
    torch.mps.empty_cache()
    m.mark("audio")
    with torch.inference_mode():
        mel = avae.decode(lat[f"a{s}"].to("mps", torch.bfloat16), return_dict=False)[0]
        wave = voc(mel).float().cpu().numpy()
    torch.mps.synchronize()
    np.save(D / f"torch-a{s}.npy", wave)
    if up is not None:
        m.mark("upsample")
        with torch.inference_mode():
            u = up(lat["half5"].to("mps", torch.bfloat16)).float().cpu().numpy()
        np.save(D / "torch-up5.npy", u)
    m.report(f"torch-{s}")


def run_mlx():
    import mlx.core as mx
    import torch
    from diffusers.utils import encode_video

    from atelier.engines.mlx_video import decode as M

    lat = torch.load(D / "latents.pt")
    snap, s = snapshot(), a.secs
    m = Meter(mx)
    m.mark("load")
    dec = M.load_video_decoder(snap / "vae")
    aud, voc = M.load_audio_decoder(snap / "audio_vae"), M.load_vocoder(snap / "vocoder")
    m.mark("audio")
    wave = M.decode_audio(aud, voc, lat[f"a{s}"])
    np.save(D / f"mlx-a{s}.npy", wave.numpy())
    if s == 5:
        m.mark("upsample")
        up = M.load_upsampler(snap / "latent_upsampler")  # loaded only for this step, as the two-stage path would
        np.save(D / "mlx-up5.npy", M.upsample(up, lat["half5"]).float().numpy())
        del up
        gc.collect()
        mx.clear_cache()
    m.mark("video")
    z = lat[f"v{s}"]
    shape = (8 * (z.shape[2] - 1) + 1, z.shape[3] * 32, z.shape[4] * 32, 3)
    px = np.lib.format.open_memmap(D / f"mlx-v{s}.npy", "w+", np.uint8, shape)  # on disk, not held in memory
    at = 0
    for c in M.decode_video(dec, z):
        px[at:at + len(c)] = c.numpy()
        at += len(c)
        print(".", end="", flush=True)
    px.flush()
    m.mark("mp4")  # the wiring streams decode_video straight into encode_video; timed apart here (torch's is not timed)
    encode_video((torch.from_numpy(px[i:i + 8]) for i in range(0, len(px), 8)), fps=24, output_path=str(D / f"mlx-{s}.mp4"),
                 audio=wave[0], audio_sample_rate=voc.sample_rate, video_chunks_number=-(-len(px) // 8))
    m.report(f"mlx-{s}")


def compare():
    import cv2

    def psnr(x, y):
        mse = ((x.astype(np.float64) - y.astype(np.float64)) ** 2).mean()
        return 99.0 if mse == 0 else 10 * np.log10(255**2 / mse)

    def ssim(x, y):  # luma, Gaussian 11 / 1.5 (as scripts/mlx_video_compare.py)
        x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float64)
        y = cv2.cvtColor(y, cv2.COLOR_RGB2GRAY).astype(np.float64)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        b = lambda v: cv2.GaussianBlur(v, (11, 11), 1.5)  # noqa: E731
        mx_, my = b(x), b(y)
        vx, vy, cxy = b(x * x) - mx_**2, b(y * y) - my**2, b(x * y) - mx_ * my
        return float((((2 * mx_ * my + c1) * (2 * cxy + c2)) / ((mx_**2 + my**2 + c1) * (vx + vy + c2))).mean())

    def lufs(w):
        f = D / "tmp.f32"
        w.T.astype(np.float32).tofile(f)
        err = subprocess.run(["ffmpeg", "-nostats", "-f", "f32le", "-ar", "48000", "-ac", "2", "-i", str(f), "-af", "ebur128",
                              "-f", "null", "-"], capture_output=True, text=True).stderr
        f.unlink()
        return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", err)[-1])

    def snr(ref, x):
        n = min(ref.shape[-1], x.shape[-1])
        ref, x = ref[..., :n].astype(np.float64), x[..., :n].astype(np.float64)
        return round(float(10 * np.log10((ref**2).sum() / ((ref - x) ** 2).sum())), 2)

    import torch
    from diffusers import AutoencoderKLLTX2Audio
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE

    lat, snap = torch.load(D / "latents.pt"), snapshot()  # float32 reference on the CPU: audio VAE + vocoder
    avae = AutoencoderKLLTX2Audio.from_pretrained(snap / "audio_vae", dtype=torch.float32).eval()
    voc = LTX2VocoderWithBWE.from_pretrained(snap / "vocoder", dtype=torch.float32).eval()
    for s in (5, 15):
        with torch.inference_mode():
            np.save(D / f"torch32-a{s}.npy", voc(avae.decode(lat[f"a{s}"].float(), return_dict=False)[0]).numpy())
    res = {}
    for s in (5, 15):
        t, mm = np.load(D / f"torch-v{s}.npy", mmap_mode="r"), np.load(D / f"mlx-v{s}.npy", mmap_mode="r")
        ps = [psnr(t[i], mm[i]) for i in range(len(t))]
        ss = [ssim(t[i], mm[i]) for i in range(len(t))]
        diff = [int(np.abs(t[i].astype(int) - mm[i].astype(int)).max()) for i in range(0, len(t), 10)]
        ta, ma, t32 = (np.load(D / f"{k}-a{s}.npy")[0] for k in ("torch", "mlx", "torch32"))
        res[f"{s}s"] = {"frames": [len(t), len(mm)], "psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(float(np.min(ps)), 2),
                        "ssim_mean": round(float(np.mean(ss)), 5), "ssim_min": round(float(np.min(ss)), 5), "max_px_diff": max(diff),
                        "audio_samples": [ta.shape[-1], ma.shape[-1]],
                        "snr_mlx_vs_torch_db": snr(ta, ma), "snr_mlx_vs_torch_f32_db": snr(t32, ma),
                        "snr_torch_vs_torch_f32_db": snr(t32, ta),
                        "lufs": {"torch": lufs(ta), "torch_f32": lufs(t32), "mlx": lufs(ma)}}
    t, mm = np.load(D / "torch-up5.npy").ravel().astype(np.float64), np.load(D / "mlx-up5.npy").ravel().astype(np.float64)
    res["upsampler"] = {"cosine": round(float(t @ mm / np.linalg.norm(t) / np.linalg.norm(mm)), 6),
                        "rel_mean_abs_diff": round(float(np.abs(t - mm).mean() / np.abs(t).mean()), 5)}
    print("RESULT " + json.dumps(res), flush=True)
    (D / "compare.json").write_text(json.dumps(res, indent=1))


{"prep": prep, "torch": run_torch, "mlx": run_mlx, "compare": compare}[a.phase]()
sys.exit(0)
