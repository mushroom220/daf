"""موقع «دف»: http://localhost:8737 — شغال على الجهاز ده بس"""
import hashlib, json, os, queue, re, shutil, socketserver, sys, threading, time, unicodedata, urllib.parse, warnings, webbrowser
from pathlib import Path
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer
warnings.filterwarnings("ignore")
from bottle import Bottle, HTTPError, HTTPResponse, request, static_file

HERE = Path(__file__).resolve().parent; SITE, DATA, SONGS = HERE / "site", HERE / "site-data", HERE.parent / "songs"
PORT = int(os.environ.get("PORT", 8737)); LIMIT = 200 << 20
AUDIO = {".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".mov", ".webm", ".mkv"}
app, jobs, todo, lock, seen = Bottle(), {}, queue.Queue(), threading.Lock(), time.monotonic()  # lock: one mix at a time
sid = lambda p: hashlib.sha1(p.read_bytes()).hexdigest()[:12]  # by content: the same song twice is one song


def title(name):
    """a readable song name out of a downloader's file name"""
    s = unicodedata.normalize("NFC", Path(name).stem); s = re.sub(r"^YTSave\.\w+_YouTube_Media_.{11}_", "", s); s = re.sub(r"_\d{3}_\d+k$", "", s)
    ar = " ".join(re.findall(r"[\u0600-\u06ff]+", s)); s = ar if len(ar) > 3 else re.sub(r"[-_]+", " ", s)
    return re.sub(r'[/\\:*?"<>|\x00-\x1f]', " ", s).strip(" .")[:80] or "أغنية"


def add(path):
    i = sid(path)
    if not (DATA / i / "meta.json").exists() and jobs.get(i, {}).get("state") not in ("wait", "work"):
        jobs[i] = dict(id=i, title=path.stem, state="wait", step="مستنية دورها", at=len(jobs)); todo.put((i, path))
    return i


def worker():
    while True:
        i, src = todo.get(); j = jobs[i]; j["state"] = "work"; j["step"] = "بجهّز"
        try:
            import daf  # torch loads here, so the page itself opens at once
            daf.say = lambda m: j.update(step=m)
            if isinstance(src, str):
                p = daf.fetch(src); q = SONGS / f"{title(p.name)}{p.suffix}"
                if not q.exists(): p.rename(q); p = q
                j["title"] = p.stem; k = sid(p); src = p
            else: k = i
            if not (DATA / k / "meta.json").exists():
                b = daf.build(src, original=True); j["step"] = "بحفظ"; d = DATA / k; d.mkdir(parents=True, exist_ok=True)
                import pyloudnorm
                m = pyloudnorm.Meter(daf.SR); lufs = m.integrated_loudness((b["v"] + b["main"] + b["ka"]).T); olufs = m.integrated_loudness(b["orig"].T)
                for n, x in (("voice", b["v"]), ("daf", b["main"]), ("light", b["ka"]), ("original", b["orig"] / max(1, abs(b["orig"]).max()))): daf.save(x, d / f"{n}.flac")
                meta = dict(id=k, title=src.stem, file=src.name, bpm=round(b["bpm"], 1), length=b["v"].shape[1] / daf.SR, breaks=b["breaks"], gain=daf.db(-13 - lufs), ogain=daf.db(-13 - olufs) * max(1, float(abs(b["orig"]).max())),
                            hits=[[round(t, 4), k2, round(x, 3)] for t, k2, x in b["hits"]], bars=[round(t, 4) for t in b["bars"]])
                (d / "meta.tmp").write_text(json.dumps(meta, ensure_ascii=False)); (d / "meta.tmp").rename(d / "meta.json")
            j.update(state="done", id=k)
        except Exception as x: print("!!", repr(x), file=sys.stderr, flush=True); j.update(state="fail", step=str(x)[:200])


@app.hook("before_request")
def local_only():
    global seen; seen = time.monotonic()  # other sites must not be able to drive this one through the browser
    ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}; o = request.headers.get("Origin")
    if request.headers.get("Host") not in ok or (request.method != "GET" and o and urllib.parse.urlparse(o).netloc not in ok): raise HTTPError(403, "local only")


def fail(m, code=400): return HTTPResponse(json.dumps({"error": m}, ensure_ascii=False), code, {"Content-Type": "application/json"})


@app.get("/")
def home(): return static_file("index.html", str(SITE), headers={"Cache-Control": "no-cache"})


@app.get("/api/songs")
def songs():
    out = []
    for f in DATA.glob("*/meta.json"):
        m = json.loads(f.read_text()); out.append(dict(id=m["id"], title=m["title"], bpm=m["bpm"], length=m["length"], state="done", at=f.stat().st_mtime))
    have = {s["id"] for s in out}; out.sort(key=lambda s: -s["at"])
    return {"songs": [j for j in sorted(jobs.values(), key=lambda j: -j["at"]) if j["state"] != "done" and j["id"] not in have] + out}


@app.post("/api/songs")
def upload():
    if request.content_type.startswith("application/json"):
        u = str((request.json or {}).get("url", "")).strip(); h = urllib.parse.urlparse(u)
        if h.scheme not in ("http", "https") or not h.netloc: return fail("اللينك ده مش مظبوط")
        i = hashlib.sha1(u.encode()).hexdigest()[:12]
        if jobs.get(i, {}).get("state") not in ("wait", "work"): jobs[i] = dict(id=i, title="أغنية من لينك", state="wait", step="مستنية دورها", at=len(jobs)); todo.put((i, u))
        return {"id": i}
    name = urllib.parse.unquote(request.query_string.partition("name=")[2]); ext = Path(name).suffix.lower()
    if ext not in AUDIO: return fail("النوع ده مش مدعوم. ارفع ملف صوت أو فيديو زي MP3 أو M4A")
    if not 0 < request.content_length <= LIMIT: return fail("الملف فاضي أو أكبر من 200 ميجا", 413)
    SONGS.mkdir(exist_ok=True); tmp = SONGS / f".up-{threading.get_ident()}"
    with open(tmp, "wb") as f: shutil.copyfileobj(request.body, f)
    i = sid(tmp)
    if (DATA / i / "meta.json").exists(): tmp.unlink(); return {"id": i, "have": True}
    t = title(name); p = SONGS / f"{t}{ext}"; n = 2
    while p.exists() and sid(p) != i: p = SONGS / f"{t} {n}{ext}"; n += 1
    tmp.replace(p); return {"id": add(p)}


@app.get("/api/ping")
def ping(): return {}


@app.delete("/api/jobs/<i:re:[0-9a-f]{12}>")
def dismiss(i):
    if jobs.get(i, {}).get("state") == "fail": jobs.pop(i)
    return {}


@app.get("/api/songs/<i:re:[0-9a-f]{12}>/<f:re:(meta.json|(voice|daf|light|original).flac)>")
def part(i, f): return static_file(f, str(DATA / i))


@app.get("/api/songs/<i:re:[0-9a-f]{12}>/mix.mp3")
def mix(i):
    f = DATA / i / "meta.json"
    if not f.exists(): return fail("الأغنية مش موجودة", 404)
    m = json.loads(f.read_text()); num = lambda k, d, lo, hi: min(max(float(request.query.get(k) or d), lo), hi)
    try: lv, lt = num("daf", 0, -30, 12), num("light", 1, 0, 3)
    except ValueError: return fail("قيمة غلط")
    import daf
    with lock: out = daf.master(dict(v=daf.load(f.parent / "voice.flac"), main=daf.load(f.parent / "daf.flac"), ka=daf.load(f.parent / "light.flac")), lv, lt); dst = f.parent / "mix.mp3"; daf.save(out, dst); body = dst.read_bytes()
    return HTTPResponse(body, 200, {"Content-Type": "audio/mpeg", "Content-Disposition": "attachment; filename*=UTF-8''" + urllib.parse.quote(f"{m['title']} - دف.mp3")})


class Server(socketserver.ThreadingMixIn, WSGIServer): daemon_threads = True
class Quiet(WSGIRequestHandler):
    def log_message(self, *a): pass


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"; openit = "--open" in sys.argv
    try: srv = Server(("127.0.0.1", PORT), Quiet)
    except OSError:  # already running
        if openit: webbrowser.open(url)
        sys.exit()
    srv.set_app(app); DATA.mkdir(exist_ok=True); SONGS.mkdir(exist_ok=True)
    for p in sorted(SONGS.iterdir()):
        if p.suffix.lower() in AUDIO: add(p)
    def rest():  # nobody has the page open and nothing is running: close, so it never lingers in the background
        while time.monotonic() - seen < 900 or any(j["state"] in ("wait", "work") for j in jobs.values()): time.sleep(20)
        srv.shutdown()
    threading.Thread(target=rest, daemon=True).start(); threading.Thread(target=worker, daemon=True).start(); print(url, flush=True)
    if openit: webbrowser.open(url)
    srv.serve_forever()
