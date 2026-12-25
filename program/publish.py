"""يجهّز نسخة الموقع اللي بتترفع على Vercel في program/online: الأغاني الجاهزة بس، من غير رفع ولا فصل صوت"""
import json, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; DATA, SITE, OUT = HERE / "site-data", HERE / "site", HERE / "online"
SE = Path("/Applications/Shutter Encoder.app/Contents/app/Library/ffmpeg"); FF = str(SE) if SE.exists() else shutil.which("ffmpeg"); LIMIT = 100e6  # Vercel's upload limit on the free plan
KIND = dict(voice=("128k", 2), daf=("96k", 2), light=("48k", 1), original=("96k", 2))


def encode(job):
    src, dst, (rate, ch) = job
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime: return
    dst.parent.mkdir(parents=True, exist_ok=True); subprocess.run([FF, "-v", "error", "-y", "-i", str(src), "-c:a", "aac_at" if sys.platform == "darwin" else "aac", "-b:a", rate, "-ac", str(ch), "-map_metadata", "-1", "-movflags", "+faststart", str(dst)], check=True)


songs = sorted((json.loads(f.read_text()) | {"at": f.stat().st_mtime} for f in DATA.glob("*/meta.json")), key=lambda m: -m["at"])
with ThreadPoolExecutor(4) as ex: list(ex.map(encode, [(DATA / m["id"] / f"{n}.flac", OUT / "s" / m["id"] / f"{n}.m4a", k) for m in songs for n, k in KIND.items()]))
for m in songs: (OUT / "s" / m["id"] / "meta.json").write_text(json.dumps({k: v for k, v in m.items() if k not in ("at", "file")}, ensure_ascii=False, separators=(",", ":")))
(OUT / "songs.json").write_text(json.dumps({"songs": [dict(id=m["id"], title=m["title"], bpm=m["bpm"], length=m["length"], state="done") for m in songs]}, ensure_ascii=False))
page = (SITE / "index.html").read_text(); assert page.count('<html lang="ar" dir="rtl">') == 1
(OUT / "index.html").write_text(page.replace('<html lang="ar" dir="rtl">', '<html lang="ar" dir="rtl" class="online">')); shutil.copy(SITE / "lame.js", OUT / "lame.js")
(OUT / "vercel.json").write_text(json.dumps({"headers": [{"source": "/(.*)", "headers": [{"key": "X-Robots-Tag", "value": "noindex, nofollow"}, {"key": "Referrer-Policy", "value": "no-referrer"}, {"key": "X-Frame-Options", "value": "DENY"}]}]}, indent=1))
size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file() and ".vercel" not in f.parts); print(f"{len(songs)} أغاني، {size / 1e6:.0f} ميجا")
if size > LIMIT: sys.exit("أكبر من 100 ميجا: حد الرفع في الخطة المجانية")
