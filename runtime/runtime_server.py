"""Runs INSIDE the Colab runtime. Haas-ja-v1.0 (+ Nemotron-3-Diarization via diar_worker.py) behind a tiny HTTP API on 127.0.0.1:9000.

POST /transcribe?ext=wav[&diarize=1][&req=ID]   body = raw audio
  -> {text, duration, elapsed, segments:[{start,end,text,speaker?}], diarized: bool, diar_error?, diar_elapsed?}
GET  /progress/<req>  -> {processed_seconds, duration}
GET  /stats  -> {ok, vram_used_mb, vram_total_mb, gpu_util_pct, temp_c?, power_w?}  (nvidia-smi; no model access)
"""
import asyncio, json, math, os, re, subprocess, tempfile, time, threading, traceback
import numpy as np
import haas_asr
from fastapi import FastAPI, Request, Header, HTTPException
import uvicorn

SR = 16000
MAX_DIAR_S = float(os.environ.get("MAX_DIAR_S", str(3 * 3600)))
GROUP = 16            # chunks per model.transcribe call (progress granularity)
SENT_END = set("。！？!?．")
GAP_BREAK = 1.5       # seconds of silence that always ends a segment
MAX_SEG_S = 25.0      # split very long sentences at a pause / comma
MIN_RUN_S, MIN_RUN_TOK = 1.0, 3   # a speaker run shorter than this inside a sentence is absorbed into its neighbour

model = None
LOAD_S = None
lock = threading.Lock()
PROGRESS = {}
DIAR = {"ready": False, "info": {}}
DIAR_URL = "http://127.0.0.1:9001"

# ---------------- ASR with token timestamps ----------------
def asr_tokens(audio, req=None):
    """-> list of (piece, start, end) in absolute seconds, and list of chunk texts."""
    spans = haas_asr.split_at_quiet_points(audio)
    toks, texts = [], []
    done = 0
    for g in range(0, len(spans), GROUP):
        grp = spans[g:g + GROUP]
        chunks = [audio[s:e] for s, e in grp]
        try:
            hyps = model.transcribe(chunks, batch_size=64, timestamps=True, verbose=False)
        except Exception:
            traceback.print_exc()   # timestamps unavailable: plain text, one token per chunk
            hyps = model.transcribe(chunks, batch_size=64, verbose=False)
        for (s, e), h in zip(grp, hyps):
            off = s / SR
            texts.append(h.text.strip())
            try:
                ct = [(c["char"][0] if isinstance(c["char"], list) else c["char"], float(c["start"]), float(c["end"])) for c in h.timestamp["char"]]
                ct = [c for c in ct if c[0]]
                # the model emits its word-start marker at frame 0 of each chunk, which glues the first word to t=0:
                # if a long silence follows it, move that token to just before the next one
                if len(ct) > 1 and ct[1][1] - ct[0][2] > 0.5:
                    d = ct[0][2] - ct[0][1]; ct[0] = (ct[0][0], ct[1][1] - d, ct[1][1])
                for p, cs, ce in ct:
                    toks.append((p, off + cs, off + ce))
            except Exception:
                if h.text.strip(): toks.append((h.text.strip(), off, e / SR))
        done = grp[-1][1]
        if req: PROGRESS[req] = round(done / SR, 2)
    return toks, texts

# ---------------- diarization ----------------
def diarize(audio):
    """-> list of (start, end, speaker_idx) from the diarizer service (diar_worker.py, own venv, port 9001)."""
    import urllib.request, soundfile as sf
    t = time.time()
    while not DIAR["ready"]:
        try:
            info = json.loads(urllib.request.urlopen(DIAR_URL + "/health", timeout=3).read())
            DIAR["info"] = info
            if info.get("ready"): DIAR["ready"] = True; break
            if info.get("error") and time.time() - t > 5: raise RuntimeError("diarizer failed to load: " + str(info["error"])[:200])
        except RuntimeError: raise
        except Exception: pass
        try:
            if open("/content/nv.done").read().strip() == "fail": raise RuntimeError("diarizer environment setup failed (see /content/nv.log)")
        except FileNotFoundError: pass
        if time.time() - t > 240: raise RuntimeError("diarizer not ready after 240 s")
        time.sleep(0.5)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.wav"); sf.write(p, audio, SR)
        rq = urllib.request.Request(DIAR_URL + "/diarize", data=json.dumps({"path": p}).encode(), headers={"content-type": "application/json"})
        try: val = json.loads(urllib.request.urlopen(rq, timeout=900).read())
        except urllib.error.HTTPError as e: raise RuntimeError("diarizer: " + e.read().decode()[:200])
    segs = []
    for line in val["segments"]:
        s, e, spk = line.split()
        segs.append((float(s), float(e), int(spk.split("_")[-1])))
    segs.sort()
    DIAR["model"] = val.get("model")
    return segs

# ---------------- segment building ----------------
def sentences(toks):  # toks: list of (piece, start, end, spk)
    """split tokens into sentence-like groups: after 。！？, at long pauses, and at pauses/commas in overlong runs."""
    out, cur = [], []
    for i, t in enumerate(toks):
        cur.append(t)
        end_here = False
        piece = t[0].rstrip()
        if piece and piece[-1] in SENT_END: end_here = True
        if i + 1 < len(toks):
            gap = toks[i + 1][1] - t[2]
            if gap > GAP_BREAK: end_here = True
            elif cur[-1][2] - cur[0][1] > MAX_SEG_S * 0.6 and (gap > 0.5 or piece.endswith("、")): end_here = True
        if end_here: out.append(cur); cur = []
    if cur: out.append(cur)
    return out

def token_speakers(toks, dsegs):
    spk = []
    for p, s, e in [t[:3] for t in toks]:
        e = max(e, s + 0.04)
        ov = {}
        for ds, de, k in dsegs:
            if de <= s: continue
            if ds >= e: break
            o = min(e, de) - max(s, ds)
            if o > 0: ov[k] = ov.get(k, 0) + o
        if ov: spk.append(max(ov, key=ov.get)); continue
        mid = (s + e) / 2; best, bd = None, 1.0   # no overlap: nearest diarization segment within 1 s
        for ds, de, k in dsegs:
            d = max(ds - mid, mid - de, 0)
            if d < bd: best, bd = k, d
        spk.append(best)
    # fill gaps with the previous (else next) known speaker
    last = next((x for x in spk if x is not None), None)
    for i, x in enumerate(spk):
        if x is None: spk[i] = last
        else: last = x
    return spk

def split_by_speaker(sent, spk):
    """split one sentence where the speaker really changes (runs shorter than MIN_RUN are absorbed)."""
    runs = []   # [speaker, i0, i1) over sent
    for i, k in enumerate(spk):
        if runs and runs[-1][0] == k: runs[-1][2] = i + 1
        else: runs.append([k, i, i + 1])
    def small(r):
        n = r[2] - r[1]; dur = sent[r[2] - 1][2] - sent[r[1]][1]
        return n < MIN_RUN_TOK or dur < MIN_RUN_S
    while len(runs) > 1:
        cand = [j for j, r in enumerate(runs) if small(r)]
        if not cand: break
        j = min(cand, key=lambda j: runs[j][2] - runs[j][1])
        nb = [x for x in (j - 1, j + 1) if 0 <= x < len(runs)]
        t = max(nb, key=lambda x: (runs[x][2] - runs[x][1]))
        a, b = sorted((j, t))
        runs[a] = [runs[t][0], runs[a][1], runs[b][2]]; del runs[b]
        # merge equal neighbours
        k = 0
        while k + 1 < len(runs):
            if runs[k][0] == runs[k + 1][0]: runs[k] = [runs[k][0], runs[k][1], runs[k + 1][2]]; del runs[k + 1]
            else: k += 1
    return [(r[0], sent[r[1]:r[2]]) for r in runs]

def build_segments(toks, dsegs, duration):
    segs = []
    if dsegs:
        spk = token_speakers(toks, dsegs)
        toks = [(t[0], t[1], t[2], k) for t, k in zip(toks, spk)]
    for sent in sentences(toks):
        if dsegs:
            parts = split_by_speaker(sent, [t[3] for t in sent])
        else:
            parts = [(None, sent)]
        for k, tk in parts:
            segs.append({"start": tk[0][1], "end": tk[-1][2], "text": "".join(t[0] for t in tk), "_k": k})
    # clamp / order: 0 <= start < end <= duration, no overlaps
    prev_end = 0.0
    cap = math.floor(duration * 100) / 100     # 2-decimal times must never exceed the (3-decimal) duration
    duration = cap
    for sg in segs:
        s = min(max(sg["start"], prev_end, 0.0), max(duration - 0.02, 0.0))
        e = min(max(sg["end"], s + 0.02), duration)
        if e <= s: s = max(e - 0.02, 0.0)
        sg["start"], sg["end"] = round(s, 2), round(max(e, s + 0.01), 2)
        if sg["end"] > duration: sg["end"] = duration; sg["start"] = max(min(sg["start"], round(duration - 0.01, 2)), 0.0)
        prev_end = sg["end"]
    if dsegs:
        order = {}
        for sg in segs:
            if sg["_k"] is not None and sg["_k"] not in order: order[sg["_k"]] = chr(ord("A") + len(order))
        for sg in segs:
            if sg["_k"] is not None: sg["speaker"] = order[sg["_k"]]
    for sg in segs: sg.pop("_k")
    return segs

# ---------------- HTTP ----------------
app = FastAPI()
TOKEN = os.environ.get("RT_TOKEN", "")

def _nvidia_stats():
    """Read-only nvidia-smi snapshot. Does not touch the model or the transcribe lock."""
    try:
        r = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.5,
        )
        if r.returncode != 0 or not (r.stdout or "").strip():
            return {"ok": False}
        parts = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 3:
            return {"ok": False}

        def num(v):
            if v in ("", "N/A", "[N/A]", "nan", "NaN"):
                return None
            try:
                return float(v)
            except ValueError:
                return None

        used, total, util = num(parts[0]), num(parts[1]), num(parts[2])
        temp = num(parts[3]) if len(parts) > 3 else None
        power = num(parts[4]) if len(parts) > 4 else None
        if used is None or total is None or util is None:
            return {"ok": False}
        out = {
            "ok": True,
            "vram_used_mb": used,
            "vram_total_mb": total,
            "gpu_util_pct": util,
        }
        if temp is not None:
            out["temp_c"] = temp
        if power is not None:
            out["power_w"] = power
        return out
    except Exception:
        return {"ok": False}

@app.get("/health")
def health():
    return {"ok": True, "load_s": LOAD_S, "diar_ready": DIAR["ready"], "diar_model": DIAR.get("model") or DIAR["info"].get("model"), "diar_info": DIAR["info"]}

@app.get("/stats")
async def stats(authorization: str = Header("")):
    if TOKEN and authorization != "Bearer " + TOKEN:
        raise HTTPException(401)
    return await asyncio.to_thread(_nvidia_stats)

@app.get("/progress/{req}")
def progress(req: str, authorization: str = Header("")):
    if TOKEN and authorization != "Bearer " + TOKEN: raise HTTPException(401)
    return {"processed_seconds": PROGRESS.get(req, 0.0)}

@app.post("/transcribe")
async def transcribe(request: Request, ext: str = "wav", diarize: int = 0, req: str = "", authorization: str = Header("")):
    if TOKEN and authorization != "Bearer " + TOKEN:
        raise HTTPException(401)
    raw = await request.body()
    ext = "".join(c for c in ext if c.isalnum())[:8] or "wav"
    # decoding, GPU inference and the diarizer call are blocking: run them in a worker thread so the event loop
    # keeps answering /health and /progress while a request is being processed
    return await asyncio.to_thread(transcribe_sync, raw, ext, diarize, req)

def transcribe_sync(raw, ext, diarize, req):
    with tempfile.NamedTemporaryFile(suffix="." + ext) as f:
        f.write(raw); f.flush()
        audio = haas_asr.load_audio(f.name)
    del raw
    dur = len(audio) / SR
    t = time.time()
    res = {"duration": round(dur, 3)}
    with lock:
        if req: PROGRESS[req] = 0.0
        toks, texts = asr_tokens(audio, req) if len(audio) else ([], [])
        res["asr_elapsed"] = round(time.time() - t, 3)
        dsegs, diar_error = None, None
        if diarize and toks:
            td = time.time()
            try:
                if dur > MAX_DIAR_S: raise RuntimeError("audio too long for diarization")
                dsegs = diarize_fn(audio)
            except Exception as e:
                diar_error = f"{type(e).__name__}: {e}"[:200]; traceback.print_exc()
            res["diar_elapsed"] = round(time.time() - td, 3)
        segs = build_segments(toks, dsegs, dur)
        if req: PROGRESS[req] = round(dur, 2)
    res["segments"] = segs
    res["text"] = "".join(s["text"] for s in segs)
    res["diarized"] = bool(dsegs)
    res["n_speakers"] = len({s.get("speaker") for s in segs if s.get("speaker")})
    if diar_error: res["diar_error"] = diar_error
    res["elapsed"] = round(time.time() - t, 3)
    if req and len(PROGRESS) > 200:
        for k in list(PROGRESS)[:100]: PROGRESS.pop(k, None)
    return res

diarize_fn = diarize

if __name__ == "__main__":
    t0 = time.time()
    model = haas_asr.load_model("dena-ai/Haas-ja-v1.0-dialogue")
    LOAD_S = round(time.time() - t0, 1)
    try:  # warm up CUDA kernels (incl. the timestamp path) so the first real request is fast
        model.transcribe([np.zeros(SR * 2, dtype=np.float32)], timestamps=True, verbose=False)
        model.transcribe([np.zeros(SR * 2, dtype=np.float32)], verbose=False)
    except Exception as e:
        print("warmup skipped:", e, flush=True)
    uvicorn.run(app, host="127.0.0.1", port=9000, log_level="warning")
