#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dnl-engine pipeline.py — Creador rápido de clips para Dub Night Live.
Uso:  python pipeline.py VIDEO --slug SLUG [--chars "A,B,C"] [--lang es] [--model medium]
      [--title T] [--age 16+] [--tags music] [--out CLIPS_ROOT] [--k N] [--cut SEG] [--force]
Flujo: copia del video -> demucs(voces) || faster-whisper(SIN VAD) -> clustering f0 ->
       clip.webm + backing.ogg + room.ogg + retratos PIL + clip.json + lines.srt + validación.
Requisitos: este venv (torch/demucs/faster-whisper/pillow/soundfile) + ffmpeg/ffprobe del sistema.
"""
import argparse, json, os, shutil, subprocess, sys, time, wave
import numpy as np
from concurrent.futures import ThreadPoolExecutor

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"FALLO {cmd[0]}: {r.stderr[-800:]}")
    return r

def probe_dur(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    return float(r.stdout.strip())

# ---------- audio ----------
def wav_read16k_mono(path):
    with wave.open(path, "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1: a = a.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ar", "16000", "-ac", "1", path + ".r.wav"])
        return wav_read16k_mono(path + ".r.wav")
    return a, sr

def f0_track(x, sr):
    idx = 11025
    if sr != idx:
        x = np.interp(np.arange(0, len(x), sr / idx), np.arange(len(x)), x).astype(np.float32)
    win, hop = 2048, 512
    f0s = []
    for s in range(0, len(x) - win, hop):
        fr = x[s:s + win] * np.hanning(win)
        if np.sqrt((fr ** 2).mean()) < 0.012:
            f0s.append(np.nan); continue
        ac = np.correlate(fr, fr, "full")[win - 1:]
        lo, hi = int(idx / 500), int(idx / 70)
        p = lo + int(np.argmax(ac[lo:hi]))
        if ac[p] < 0.25 * ac[0]: f0s.append(np.nan); continue
        d = ac[p]
        ref = ac[p - 1] if p > 0 else d; nxt = ac[p + 1] if p + 1 < len(ac) else d
        den = ref - 2 * d + nxt
        shift = 0.5 * (ref - nxt) / den if abs(den) > 1e-12 else 0.0
        f0s.append(idx / (p + np.clip(shift, -1, 1)))
    return np.array(f0s)

def seg_f0(voc, sr, t0, t1):
    f = f0_track(voc[int(t0 * sr):int(t1 * sr)], sr)
    f = f[~np.isnan(f)]
    return float(np.median(f)) if len(f) > 8 else 250.0

def kmeans(vectors, k, iters=40):
    pts = np.asarray(vectors, dtype=float)
    if pts.ndim == 1: pts = pts.reshape(-1, 1)
    n = len(pts)
    if k >= n: return list(range(n)), pts
    centers = [pts[np.argmax(((pts - pts[i]) ** 2).sum(1))] for i in
               [int(np.argmax(((pts - pts[0]) ** 2).sum(1)))]][:1]
    for _ in range(k - 1):
        d = np.min(((pts[:, None] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(pts[int(np.argmax(d))])
    centers = np.array(centers)
    for _ in range(iters):
        lab = np.argmin(((pts[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        newc = np.array([pts[lab == i].mean(0) if (lab == i).any() else centers[i] for i in range(k)])
        if np.allclose(newc, centers): break
        centers = newc
    return lab.tolist(), centers

# ---------- portraits ----------
def portraits(dst_dir, names, colors):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(dst_dir, exist_ok=True)
    try: font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 260)
    except Exception: font = ImageFont.load_default()
    for i, (nm, col) in enumerate(zip(names, colors), 1):
        R, G, B = int(col[1:3], 16), int(col[3:5], 16), int(col[5:7], 16)
        img = Image.new("RGB", (512, 512), (18, 18, 26)); d = ImageDraw.Draw(img)
        for y in range(0, 512, 4):
            for x in range(0, 512, 4):
                t = (x + y) / 1024.0
                d.rectangle([x, y, x + 4, y + 4],
                            fill=(int(18 + (R - 18) * t * .85), int(18 + (G - 18) * t * .85), int(26 + (B - 26) * t * .85)))
        d.ellipse([36, 36, 476, 476], outline=col, width=10)
        ini = nm.strip()[0].upper()
        bb = d.textbbox((0, 0), ini, font=font)
        d.text(((512 - bb[2] + bb[0]) // 2 - bb[0], (512 - bb[3] + bb[1]) // 2 - bb[1] - 10), ini, font=font, fill=(255, 255, 255))
        img.save(os.path.join(dst_dir, f"p-c{i}.png"))

# ---------- main ----------
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--slug", required=True)
ap.add_argument("--chars", default="PERSONAJE 1"); ap.add_argument("--lang", default="es")
ap.add_argument("--model", default="medium"); ap.add_argument("--title", default="")
ap.add_argument("--age", default="16+"); ap.add_argument("--tags", default="music")
ap.add_argument("--out", default=r"C:\Users\mcmar\AppData\Roaming\dub-night-live\clips")
ap.add_argument("--k", type=int, default=0); ap.add_argument("--cut", type=float, default=0)
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

names = [c.strip() for c in a.chars.split(",") if c.strip()]
k = a.k or len(names)
colors = ["#c94f6d", "#e040a0", "#4a8f6b", "#5b8dd6", "#d6a55b", "#8f5bd6"][:k]
work = os.path.join(os.environ.get("TEMP", "/tmp"), "dnl-pipeline", a.slug)
os.makedirs(work, exist_ok=True)
dst = os.path.join(a.out, a.slug)
if os.path.exists(dst) and not a.force:
    sys.exit(f"EL SLUG YA EXISTE: {dst} (usa --force)")

# 1) copia + audio 16k
src = os.path.abspath(a.video)
vid = os.path.join(work, "source.mp4")
shutil.copy2(src, vid)
log(f"copia OK ({probe_dur(vid):.1f}s)")
wav16 = os.path.join(work, "audio16k.wav")
run(["ffmpeg", "-y", "-v", "error", "-i", vid, "-ar", "16000", "-ac", "1", wav16])
if a.cut > 0:
    trimmed = os.path.join(work, "trimmed.mp4")
    run(["ffmpeg", "-y", "-v", "error", "-i", vid, "-t", str(a.cut), "-c", "copy", trimmed])
    vid = trimmed; log(f"recortado a {a.cut}s")
duration_s = probe_dur(vid)
if duration_s * 1000 > 210000:
    sys.exit(f"duración {duration_s:.1f}s excede el límite del juego (210s). Usa --cut.")

# 2) demucs || whisper (paralelo)
def do_demucs():
    try:
        import torch
        dev = "cuda" if getattr(torch, "cuda", None) is not None and torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu"
    run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-d", dev, "-n", "htdemucs", "-o", os.path.join(work, "sep"), vid])
    return dev
def do_whisper():
    from faster_whisper import WhisperModel
    x, sr = wav_read16k_mono(wav16)
    m = WhisperModel(a.model, device="cpu", compute_type="int8")
    segs, _ = m.transcribe(x, language=a.lang, word_timestamps=True, beam_size=5,
                           condition_on_previous_text=False, vad_filter=False)  # VAD ON corta la música
    return [(s.start, s.end, s.no_speech_prob, s.text.strip()) for s in segs]
with ThreadPoolExecutor(2) as ex:
    f1 = ex.submit(do_demucs); f2 = ex.submit(do_whisper)
    dev = f1.result(); segs = f2.result()
log(f"demucs({dev}) + whisper OK: {len(segs)} segmentos")

# 3) voz aislada + f0 + clustering
voc_path = os.path.join(work, "sep", "htdemucs", os.path.splitext(os.path.basename(vid))[0], "vocals.wav")
voc, vsr = wav_read16k_mono(voc_path)
f0s = [seg_f0(voc, vsr, s, e) for s, e, n, t in segs]
lab, centers = kmeans(f0s, min(k, len(f0s)))
centers_arr = np.asarray(centers, dtype=float).ravel()
order = np.argsort(centers_arr)  # clusters por f0 asc
rank = {int(c): r for r, c in enumerate(order)}
log("clusters f0: " + ", ".join(f"{centers_arr[i]:.0f}Hz->{names[rank[i]] if rank[i]<len(names) else '?'}" for i in range(len(centers_arr))))

# 4) líneas (descarta alucinaciones nsp>0.9 y texto vacío)
lines = []
for (s, e, n, t), cl in zip(segs, lab):
    if n > 0.9 and len(t) < 3: continue
    ci = names[rank[cl]] if rank[cl] < len(names) else names[0]
    lines.append({"start_ms": int(round(s * 1000)), "end_ms": int(round(e * 1000)),
                  "character": f"c{names.index(ci)+1}", "text": t})
DUR = int(round(duration_s * 1000))
if lines and lines[-1]["end_ms"] < DUR - 4000:
    lines[-1]["end_ms"] = DUR  # la última línea llega al final real
for l in lines: l["end_ms"] = min(l["end_ms"], DUR)

# 5) salidas del clip
os.makedirs(dst, exist_ok=True)
pdir = os.path.join(dst, "portraits"); portraits(pdir, names, colors)
run(["ffmpeg", "-y", "-v", "error", "-i", vid, "-vf", "scale=640:360,fps=30",
     "-c:v", "libvpx-vp9", "-crf", "34", "-b:v", "0", "-deadline", "good", "-cpu-used", "4",
     "-c:a", "libopus", "-b:a", "96k", "-ar", "48000", "-ac", "2", os.path.join(dst, "clip.webm")])
nv = os.path.join(work, "sep", "htdemucs", os.path.splitext(os.path.basename(vid))[0], "no_vocals.wav")
run(["ffmpeg", "-y", "-v", "error", "-i", nv, "-c:a", "libvorbis", "-q:a", "6", os.path.join(dst, "backing.ogg")])
run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"anoisesrc=color=brown:amplitude=0.05:seed=7",
     "-t", f"{duration_s:.3f}", "-af", "lowpass=f=400,volume=0.6", "-ar", "48000", "-ac", "2",
     "-c:a", "libvorbis", "-q:a", "4", os.path.join(dst, "room.ogg")])

chars_json = [{"id": f"c{i+1}", "name": nm, "color": colors[i], "portrait": f"portraits/p-c{i+1}.png"}
              for i, nm in enumerate(names)]
clip = {"format_version": 1, "title": a.title or os.path.splitext(os.path.basename(src))[0][:120],
        "description": f"{len(lines)} líneas, {len(names)} personajes — pipeline dnl-engine",
        "language": a.lang, "age_rating": a.age, "video": "clip.webm",
        "backing_audio": "backing.ogg", "room_audio": "room.ogg", "duration_ms": DUR,
        "thumbnail_ms": min(30000, DUR), "characters": chars_json, "lines": lines,
        "tags": [t.strip() for t in a.tags.split(",")], "custom_tags": [], "credits": {}}
with open(os.path.join(dst, "clip.json"), "w", encoding="utf-8") as f:
    json.dump(clip, f, ensure_ascii=False, indent=1)

def ts(ms): return f"{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}"
with open(os.path.join(dst, "lines.srt"), "w", encoding="utf-8") as f:
    for i, l in enumerate(lines):
        nm = next(c["name"] for c in chars_json if c["id"] == l["character"])
        f.write(f"{i+1}\n{ts(l['start_ms'])} --> {ts(l['end_ms'])}\n[{nm}] {l['text']}\n")

# 6) validación + resumen
errs = []
ids = {c["id"] for c in chars_json}; prev = -1
for i, l in enumerate(lines):
    if l["character"] not in ids: errs.append(f"l{i}: char inválido")
    if l["start_ms"] >= l["end_ms"]: errs.append(f"l{i}: start>=end")
    if l["start_ms"] < prev: errs.append(f"l{i}: solapa")
    prev = l["end_ms"]
from collections import Counter
cnt = Counter(next(c["name"] for c in chars_json if c["id"] == l["character"]) for l in lines)
cov = sum(l["end_ms"] - l["start_ms"] for l in lines) / DUR
print("\n=== RESUMEN ===")
print(f"clip: {dst}")
print(f"errores: {errs or 'ninguno'}")
print(f"líneas: {len(lines)} | duración: {DUR}ms | cobertura: {cov*100:.1f}%")
print(f"última línea termina: {lines[-1]['end_ms']}ms / {DUR}ms")
print("por personaje:", dict(cnt))
log("FIN")