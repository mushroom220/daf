"""يشيل المزيكا من أي أغنية ويحط دف مكان الدرمز.
python daf.py [ملف|لينك ...] [--daf-db -6.5]
من غير ملفات: يشتغل على كل اللي في فولدر songs ولسه مش في done."""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import librosa, numpy as np, pyloudnorm, torch
from scipy.ndimage import median_filter
from scipy.signal import butter, savgol_filter, sosfiltfilt
from pedalboard import HighpassFilter, Limiter, Pedalboard, Reverb

ROOT = Path(__file__).resolve().parent.parent
SONGS, DONE, SAMPLES = ROOT / "songs", Path(os.environ.get("DAF_DONE", ROOT / "done")), Path(__file__).parent / "samples"
SR = 44100
AUDIO = {".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".mov", ".webm", ".mkv"}
SE = Path("/Applications/Shutter Encoder.app/Contents/app/Library")  # /usr/local/bin/ffmpeg is a broken CapCut link
FF = str(SE / "ffmpeg") if (SE / "ffmpeg").exists() else shutil.which("ffmpeg")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
db = lambda x: 10 ** (x / 20)
say = lambda m: print("  " + m, flush=True)  # app.py points this at its window


def fetch(url):
    say("بحمّل الأغنية")
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "--no-playlist", "--js-runtimes", f"node:{shutil.which('node') or '/usr/local/bin/node'}",
        "--ffmpeg-location", str(Path(FF).parent), "-f", "bestaudio[ext=m4a]/bestaudio", "-P", str(SONGS), "-o", "%(title).80s.%(ext)s",
        "--print", "after_move:filepath", "--no-warnings", url], capture_output=True, text=True)
    if "not a bot" in out.stderr or "429" in out.stderr: raise RuntimeError("يوتيوب موقف التحميل دلوقتي. حط ملف الأغنية في فولدر songs")
    if out.returncode: raise RuntimeError("التحميل فشل: " + out.stderr.strip()[-200:])
    return Path(out.stdout.strip().splitlines()[-1])


def load(path):
    raw = subprocess.run([FF, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    if not raw.stdout: raise RuntimeError("الملف مش مقروء: " + raw.stderr.decode()[-200:])
    return np.frombuffer(raw.stdout, np.float32).reshape(-1, 2).T.copy()


def separate(y):
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    m = get_model("htdemucs_ft").eval(); x = torch.from_numpy(y); mu, sd = x.mean(), x.std() + 1e-8
    with torch.no_grad(): s = apply_model(m, ((x - mu) / sd)[None], device=DEV, split=True, overlap=.25)[0] * sd + mu
    return {n: s[i].cpu().numpy() for i, n in enumerate(m.sources)}


def analyse(path):
    c = ROOT / "program" / "cache" / f"{path.stem}-{path.stat().st_size}.npz"
    if not c.exists():
        y = load(path); say("بعزل الصوت عن المزيكا"); st = separate(y); say("بحدد التمبو"); e, n, bpm, fixed = bars(y, st["drums"]); c.parent.mkdir(exist_ok=True)
        np.savez(c, vocals=st["vocals"].astype(np.float16), drums=st["drums"].astype(np.float16), bass=st["bass"].astype(np.float16), e=e, n=n, bpm=bpm, fixed=fixed)
    z = np.load(c); return {k: z[k].astype(np.float32) for k in ("vocals", "drums", "bass") if k in z}, z["e"], int(z["n"]), float(z["bpm"]), bool(z["fixed"])


def onset(y, lo, hi, hop=128):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)); f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    e = np.log1p(30 * S[(f >= lo) & (f < hi)].mean(0)); return np.maximum(np.diff(e, prepend=e[0]), 0)


def bars(y, drums):
    """bar start times (n+1 edges) — a fixed grid when the song keeps one tempo, else the tracked beats"""
    from beat_this.inference import Audio2Beats
    b, d = Audio2Beats("final0", DEV, dbn=False)(y.T, SR)
    if len(b) < 16: raise RuntimeError("مالقيتش إيقاع واضح في الأغنية")
    g = np.abs(np.diff(b) / median_filter(np.diff(b), 9) - 1) < .2  # drop stray beats (drum breaks) before counting
    b = b[np.concatenate([[False], g]) | np.concatenate([g, [False]])]; gap = np.diff(b)
    i = np.concatenate([[0], np.cumsum(np.maximum(np.round(gap / median_filter(gap, 9)), 1))])
    per, off = np.polyfit(i, b, 1)
    for _ in range(3):
        ok = np.abs(b - (off + per * i)) < .06
        if ok.sum() > 8: per, off = np.polyfit(i[ok], b[ok], 1)
    fixed = np.mean(np.abs(b - (off + per * i)) < .05) > .85
    di = np.round((d - off) / per).astype(int) if fixed else np.array([i[np.abs(b - t).argmin()] for t in d]).astype(int); gaps = np.diff(di).tolist()
    n = 3 if gaps.count(3) + gaps.count(6) > gaps.count(4) + gaps.count(2) else 4
    votes = np.bincount(di % n, minlength=n); ph = votes.argmax()
    if n == 4 and votes[(ph + 2) % 4] > .7 * votes[ph]: ph = np.bincount(di[:6] % 4, minlength=4).argmax()  # which half comes first is a tie: trust the opening
    if fixed:  # beats come on a 20 ms raster: settle tempo and offset on the drum hits
        o = onset(librosa.to_mono(drums), 40, 900); t = np.arange(len(o)) * 128 / SR
        c = [(abs(z := np.sum(o * np.exp(-2j * np.pi * t * 2 / p))), p, z) for p in per * np.linspace(.9985, 1.0015, 61)]
        _, p, z = max(c, key=lambda v: v[0]); o8 = (-np.angle(z) / (2 * np.pi) % 1) * p / 2
        k = round((off + per * len(b) / 2 - o8 - p * len(b) / 2) / (p / 2)); new = o8 + k * p / 2
        if abs(new - (off + (per - p) * len(b) / 2)) < .045: per, off = p, new
    k0 = -int(off // per) - 1; k = np.arange(k0, int((y.shape[1] / SR - off) / per) + 2)
    if fixed: grid = off + .008 + per * k  # +8 ms: measured lag between the onset curve and the hit itself
    else:
        full = np.arange(int(i[-1]) + 1); grid = np.interp(k, full, savgol_filter(np.interp(full, i, b), 7, 2), left=np.nan, right=np.nan)
    m = ~np.isnan(grid); k, grid = k[m], grid[m]; bpm = 60 / per
    if n == 4 and bpm > 150: n = 8; ph = max((ph, ph + 4), key=lambda q: np.sum(di % 8 == q))
    e = grid[(k - ph) % n == 0]; e = e[e > -.02]
    if n == 4 and bpm < 65: e = np.sort(np.concatenate([e, (e[1:] + e[:-1]) / 2]))
    return np.maximum(e, 0), n, bpm, fixed


def low(x): return sosfiltfilt(butter(4, [30, 130], "bandpass", fs=SR, output="sos"), librosa.to_mono(x))


def eight_o_eight(bass):
    """trap songs: the kick is an 808 and lands in the bass stem. Every fresh attack there: when it starts (half way up its rise), level in dB (0 = loud)"""
    h = 64; x = low(bass); r = np.convolve(np.mean(x[:len(x) // h * h].reshape(-1, h) ** 2, 1), np.ones(12) / 12, "same"); lv = 10 * np.log10(r + 1e-12); lv -= np.percentile(lv, 95)
    rise = lv - np.min([np.roll(lv, k) for k in range(16, 53, 2)], 0); rise[:53] = 0; top = np.max([np.roll(rise, k) for k in range(-36, 37)], 0); t = []
    pk = np.flatnonzero((lv > -14) & (rise >= 6) & (rise == top))
    for i in pk:
        a = max(i - 90, 0); w = lv[a:i + 20]; m = int(w[:i - a + 1].argmin()); t.append((a + m + int(np.flatnonzero(w[m:] >= (w[m] + w[m:].max()) / 2)[0])) * h / SR)
    return np.array(t), np.array([lv[k:k + 64].max() for k in pk])


def transcribe(drums, bass=None):
    """every hit the drummer plays: (time, dum|tak|ka, velocity). Breaks, fills and pattern changes come out as they are."""
    hop = 256; S = np.abs(librosa.stft(librosa.to_mono(drums), n_fft=2048, win_length=1024, hop_length=hop))
    V = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=72, fmin=30, fmax=16000, norm=None) @ S + 1e-6; f = librosa.mel_frequencies(72, fmin=30, fmax=16000)
    W = np.stack([np.where(f < 130, 1, .03), np.where((f > 160) & (f < 6000), 1, .03), np.where(f > 6500, 1, .02)], 1); prior = W = W / W.sum(0); H = np.maximum(W.T @ V, 1e-6) / 10
    for i in range(60):  # KL-NMF: kick / snare / hat templates that bend to this song's own kit
        H *= (W.T @ (V / (W @ H + 1e-9))) / W.sum(0)[:, None]
        if i >= 10: W = W * ((V / (W @ H + 1e-9)) @ H.T) / H.sum(1); W = np.where(prior > prior.max(0) * .1, W, np.minimum(W, W.max(0) * .25)); W /= W.sum(0)
    found = []
    for h in H:
        h = np.convolve(h, [.25, .5, .25], "same"); d = np.maximum(h - np.minimum(np.roll(h, 4), np.roll(h, 6)), 0); d[:6] = 0
        pk = np.flatnonzero((d >= np.max([np.roll(d, k) for k in range(-7, 8)], 0)) & (d > 0)); lv = 20 * np.log10(d[pk] + 1e-9)
        lv -= np.percentile(lv[lv > lv.max() - 20], 80); m = lv > -14; found.append((pk[m] * hop / SR, lv[m]))
    (kt, kl), (st, sl), (ht, hl) = found
    ring = np.array([np.any((t - kt > .03) & (t - kt < .17) & (l < kl - 8)) for t, l in zip(kt, kl)], bool); kt, kl = kt[~ring], kl[~ring]  # a kick's own tail is not a second hit
    at = lambda t, T, L: max(L[np.abs(T - t) < .035], default=-99.)
    ks, sk = np.array([at(t, st, sl) for t in kt]), np.array([at(t, kt, kl) for t in st])
    kick = (kl >= ks - 5) | (kl > -4); snare = (sl >= sk + 5) & (sk < -4)  # each hit leaks into the other band: the louder side names it
    if np.mean(ks[kick & (kl > -6)] > -6) < .5: snare |= (sl > -6) & (sk > -6)  # clap layered on some kicks = both; on most kicks = just the kick's click
    kt, kl, st, sl = kt[kick], kl[kick], st[snare], sl[snare]; deep = np.zeros(0)
    if bass is not None:
        at90 = lambda x, t: 10 * np.log10(np.mean(x[int(t * SR):int((t + .09) * SR)] ** 2) + 1e-12); ld, lb = low(drums), low(bass); t8, l8 = eight_o_eight(bass)
        if len(t8) > max(8, 1.5 * len(kt)) and np.median([at90(lb, t) for t in t8]) - (np.median([at90(ld, t) for t in kt]) if len(kt) else -99) > 10:
            own8 = np.array([np.all(np.abs(t8 - t) > .09) for t in kt], bool) & (kl > -8); deep = t8; kt, kl = np.concatenate([t8, kt[own8]]), np.concatenate([l8, kl[own8]])  # + kicks hit while an 808 still rings
    b = np.array([np.all(np.abs(np.concatenate([kt, st]) - t) > .035) for t in ht], bool)
    ev = [(t, "dum", 10 ** (.7 * min(l, 2) / 20)) for t, l in zip(kt, kl)] + [(t, "tak", .6 * 10 ** (.8 * min(l, 2) / 20)) for t, l in zip(st, sl)]
    ev += [(t, "ka", .16 * 10 ** (.5 * min(l, 2) / 20)) for t, l in zip(ht[b], hl[b])]
    A = attack(librosa.to_mono(drums)); w = int(.022 * SR / 32)  # the drummer's own time, to the millisecond
    def own(t, E=A):
        c = int(t * SR / 32); q = E[max(c - w, 0):c + w]; return (max(c - w, 0) + int(q.argmax())) * 32 / SR if len(q) and q.max() > 0 else t
    if not len(deep): return sorted((float(own(t)), k, float(v)) for t, k, v in ev)
    sharp = np.sort([own(t) for t in np.concatenate([st, ht])]); B = attack(librosa.to_mono(bass)); out = []  # an 808 swells slowly: the hat or clap struck with it says exactly when
    for t, k, v in ev:
        if k == "dum": n = sharp[np.abs(sharp - t).argmin()]; t = n if abs(n - t) < .045 else own(t, B)
        else: t = own(t)
        out.append((float(t), k, float(v)))
    out.sort(key=lambda x: (x[0], -x[2])); res = []; last = -1.
    for x in out:
        if x[1] == "dum":
            if x[0] - last < .09: continue
            last = x[0]
        res.append(x)
    dums = np.array([x[0] for x in res if x[1] == "dum"]); return [x for x in res if x[1] != "ka" or np.abs(dums - x[0]).min() > .02]


def attack(y):
    m = len(y) // 32; r = np.sqrt(np.convolve(np.mean(y[:m * 32].reshape(m, 32) ** 2, 1), np.ones(4) / 4, "same")); r = np.log1p(r / (np.percentile(r, 95) + 1e-9) * 20)
    return np.maximum(np.convolve(r, [1, 1, 0, -1, -1], "same"), 0)


def line_up(daf, drums):
    """samples to shift the whole daf by, so its attack meets the drums' attack"""
    a, b = (attack(librosa.to_mono(x)) for x in (drums, daf)); n = 2 * len(a); c = np.fft.irfft(np.fft.rfft(a - a.mean(), n) * np.conj(np.fft.rfft(b - b.mean(), n)), n)
    L = int(.02 * SR / 32); k = (int(np.concatenate([c[-L:], c[:L + 1]]).argmax()) - L) * 32; return k


def synth(kind, rng):
    n = int(.55 * SR); t = np.arange(n) / SR; ratios = [1, 1.59, 2.14, 2.3, 2.65, 2.92, 3.5]
    f0, dec, amp, click, cd = {"dum": (118, .075, [1, .45, .22, .15, .1, .07, .04], .25, .006),
        "tak": (300, .04, [.55, 1, .7, .55, .5, .4, .3], .9, .012), "ka": (360, .022, [.4, 1, .7, .6, .5, .4, .3], .8, .008)}[kind]
    f0 *= rng.uniform(.98, 1.02); glide = 1 + .12 * np.exp(-t / .018)
    y = sum(a * rng.uniform(.8, 1.2) * np.exp(-t / (dec / r ** .5)) * np.sin(2 * np.pi * np.cumsum(f0 * r * glide) / SR + rng.uniform(0, .4)) for r, a in zip(ratios, amp))
    noise = np.convolve(rng.standard_normal(n), np.hanning(14 if kind == "dum" else 7), "same"); y += click * noise / np.abs(noise).max() * np.exp(-t / cd)
    y *= np.minimum(t / .0008, 1); return (y / np.abs(y).max()).astype(np.float32)


def hits(rng):
    out = {}
    for k in ("dum", "tak", "ka"):
        real = [librosa.to_mono(load(f)) for f in sorted(SAMPLES.glob(k + "*")) if f.suffix.lower() in AUDIO]
        real = [librosa.effects.trim(r, top_db=35, frame_length=256, hop_length=32)[0] for r in real]
        out[k] = [r / np.abs(r).max() for r in real] or [synth(k, rng) for _ in range(4)]
    out["real"] = any(SAMPLES.glob("dum*")); return out


def play(ev, length, rng):
    """three players, slightly apart in time, pitch and place; the light hits are one player only, on their own layer"""
    H = hits(rng); real = H.pop("real"); main, ka = (np.zeros((2, length + SR), np.float32) for _ in range(2))
    V = [{k: [librosa.resample(h, orig_sr=SR, target_sr=SR * q) for h in v] for k, v in H.items()} for q in (1, 1.035, .97)]
    for t, k, v in ev:
        out = ka if k == "ka" else main
        for p, (pan, g) in enumerate(((0, 1), (-.5, .55), (.5, .5))):
            if p and v < .3: break
            h = V[p][k][rng.integers(len(V[p][k]))]; a = max(int((t + (rng.uniform(0, .005) if p else 0)) * SR), 0); m = min(len(h), out.shape[1] - a)
            if m > 0: out[:, a:a + m] += h[:m] * v * g * rng.uniform(.93, 1.04) * np.array([[min(1, 1 - pan)], [min(1, 1 + pan)]])
    g = db(-20) / np.sqrt(np.mean(main ** 2) + 1e-12); fx = lambda x: Pedalboard([HighpassFilter(45), Limiter(-4, 60), Reverb(room_size=.18, damping=.7, wet_level=.1, dry_level=.9, width=1)])(x * g, SR)[:, :length]
    return fx(main), fx(ka), real


def build(path, original=False):
    """everything a mix needs, already trimmed and lined up: voice, daf, light hits, where each hit and bar falls"""
    if not path.exists(): raise RuntimeError("الملف مش موجود")
    st, e, n, bpm, fixed = analyse(path); say("بقرا ضربات الدرمز"); v = Pedalboard([HighpassFilter(85)])(st["vocals"], SR); size = v.shape[1]
    ev = transcribe(st["drums"], st.get("bass"))
    if len(ev) < 8: raise RuntimeError("الأغنية دي مافيهاش درمز أمشي وراها")
    ix = np.minimum((e * SR).astype(int), size); rms = lambda s: np.array([np.sqrt(np.mean(s[:, i:j] ** 2) + 1e-12) if j > i else 1e-6 for i, j in zip(ix, ix[1:])])
    rv = rms(v); sung = rv > np.percentile(rv, 90) * db(-24); beat = np.histogram([t for t, k, x in ev if x > .1], e)[0] > 0
    say("بركّب الدف"); main, ka, real = play(ev, size, np.random.default_rng(7)); k = line_up(main + ka, st["drums"]); main, ka = np.roll(main, k, 1), np.roll(ka, k, 1)
    act = np.repeat(sung & beat if (sung & beat).any() else beat, np.diff(ix)); lev = lambda x: np.sqrt(np.mean(x[:, ix[0]:ix[-1]][:, act] ** 2) + 1e-12)
    g = lev(v) / lev(main) * db(-6.5); main, ka = main * g, ka * g
    live = sung | beat; w = np.flatnonzero(live); keep = np.zeros(len(live), bool); keep[w[0]:w[-1] + 2] = True  # only dead air goes
    for p, q in zip(w, w[1:]):
        if q - p > 3: keep[p + 2:q - 1] = False
    f = int(.012 * SR); r = np.linspace(0, 1, f, dtype=np.float32); ed = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(int), [0]]))); seg = [(ix[p], ix[q]) for p, q in zip(ed[::2], ed[1::2])]
    def splice(x):
        out = np.zeros((2, 0), np.float32)
        for a, b in seg:
            s = x[:, a:b].copy(); s[:, :f] *= r
            if out.shape[1]: out[:, -f:] = out[:, -f:] * (1 - r) + s[:, :f]; s = s[:, f:]
            out = np.concatenate([out, s], 1)
        out[:, -SR // 2:] *= np.linspace(1, 0, SR // 2, dtype=np.float32); return out
    def when(t):  # song time -> time in the result, None if that part was cut
        at = 0
        for a, b in seg:
            if a <= t * SR < b: return (at + t * SR - a) / SR
            at += b - a - f
    res = dict(v=splice(v), main=splice(main), ka=splice(ka), bpm=bpm, fixed=fixed, beats=n, real=real, breaks=int((~beat[w[0]:w[-1] + 1]).sum()),
               hits=[(when(t), "dtk".index(k[0]), x) for t, k, x in ev if when(t) is not None], bars=[when(t) for t, q in zip(e, keep) if q],
               raw=dict(ev=np.array([(t, "dtk".index(k[0]), x) for t, k, x in ev]), v=v, daf=main + ka, e=e, keep=keep, drums=st["drums"]))
    if original: res["orig"] = splice(np.pad(load(path), ((0, 0), (0, SR)))[:, :size])
    return res


def master(b, daf_db=0., light=1.):
    out = b["v"] + (b["main"] + b["ka"] * light) * db(daf_db); m = pyloudnorm.Meter(SR)
    for _ in range(3): out = Pedalboard([Limiter(-1.6, 80)])(out * db(-12 - m.integrated_loudness(out.T)), SR)
    return out * min(1, db(-1.2) / np.abs(librosa.resample(out, orig_sr=SR, target_sr=SR * 4)).max())


def save(x, dst):
    fmt = ["-b:a", "320k"] if Path(dst).suffix == ".mp3" else ["-sample_fmt", "s16"]
    subprocess.run([FF, "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(len(x)), "-i", "-", *fmt, str(dst)], input=x.T.astype("<f4").tobytes(), check=True)


def make(path, a):
    b = build(path); out = master(b, a.daf_db + 6.5); DONE.mkdir(exist_ok=True); dst = DONE / f"{path.stem} - دف.mp3"; save(out, dst); c = np.bincount([k for _, k, _ in b["hits"]], minlength=3)
    say(f"✓ {dst.name} | {b['bpm']:.1f} BPM | دم {c[0]} تك {c[1]} | سكتات {b['breaks']} مازورة | {out.shape[1] / SR:.0f}ث | دف {'حقيقي' if b['real'] else 'مولّد'}")
    if a.debug: np.savez(a.debug, **b["raw"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("songs", nargs="*")
    ap.add_argument("--daf-db", type=float, default=-6.5); ap.add_argument("--debug")
    a = ap.parse_args(); SONGS.mkdir(exist_ok=True)
    todo = a.songs or [str(p) for p in sorted(SONGS.iterdir()) if p.suffix.lower() in AUDIO and not (DONE / f"{p.stem} - دف.mp3").exists()]
    if not todo: print("مفيش أغاني جديدة في فولدر songs")
    bad = 0
    for s in todo:
        print("•", Path(s).stem, flush=True)
        try: make(fetch(s) if s.startswith("http") else Path(s).expanduser(), a)
        except Exception as x: bad = 1; print(f"  ✗ {s}: {x}", flush=True)
    sys.exit(bad)
