"""Runs INSIDE the Colab runtime. Cohere Transcribe 2.0 (+ Nemotron-3-Diarization via diar_worker.py) behind a tiny HTTP API on 127.0.0.1:9000.

POST /transcribe?ext=wav[&diarize=1][&req=ID]   body = raw audio
  -> {text, duration, elapsed, segments:[{start,end,text,speaker?}], diarized: bool, diar_error?, diar_elapsed?}
GET  /progress/<req>  -> {processed_seconds, duration}
GET  /stats  -> {ok, vram_used_mb, vram_total_mb, gpu_util_pct, temp_c?, power_w?}  (nvidia-smi; no model access)
"""
import asyncio, json, math, os, re, subprocess, tempfile, time, threading, traceback, zlib
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Request, Header, HTTPException
import uvicorn

MODEL_ID = os.environ.get("ASR_MODEL", "CohereLabs/cohere-transcribe-2.0")
MODEL_REV = os.environ.get("ASR_REV", "48365bd792a8542f8a833ee468c261106a9dc80d")   # pinned; must match the bootstrap download
SR = 16000
MAX_DIAR_S = float(os.environ.get("MAX_DIAR_S", str(3 * 3600)))
TRANSCRIPT_MODE = os.environ.get("ASR_TRANSCRIPT_MODE", "clean")   # "clean" (suppresses filler-induced loops) or "verbatim"
USE_VAD = os.environ.get("ASR_VAD", "1") == "1"
VAD_THRESHOLD = float(os.environ.get("ASR_VAD_THRESHOLD", "0.35"))
VAD_MIN_SILENCE_MS = int(os.environ.get("ASR_VAD_MIN_SILENCE_MS", "350"))
VAD_PAD_S = float(os.environ.get("ASR_VAD_PAD_S", "0.25"))
VAD_MAX_GAP_S = float(os.environ.get("ASR_VAD_MAX_GAP_S", "3.0"))   # do not merge across silences longer than this
MAX_CHUNK_S = min(33.0, float(os.environ.get("ASR_MAX_CHUNK_S", "28.0")))   # <35 s so the processor's energy splitter never fires
BATCH_CHUNKS = max(1, int(os.environ.get("ASR_BATCH_CHUNKS", "8")))   # max chunks per generate() call (VRAM cap + smooth progress)
TOK_PER_S = float(os.environ.get("ASR_TOK_PER_S", "35"))   # per-chunk max_new_tokens budget per second of audio
REP_CR = float(os.environ.get("ASR_REP_CR", "2.6"))        # windowed/overall CR above this triggers retry decode
DROP_CR = float(os.environ.get("ASR_DROP_CR", "3.2"))      # still above this after retry + split + trim -> drop chunk
REP_WIN_CHARS = int(os.environ.get("ASR_REP_WIN_CHARS", "80"))
RETRY_REP_PENALTY = float(os.environ.get("ASR_RETRY_REP_PENALTY", "1.10"))
RETRY_NO_REPEAT_NGRAM = int(os.environ.get("ASR_RETRY_NO_REPEAT_NGRAM", "6"))
SENT_END = set("。！？!?．")
SNAP_PUNCT = set("、。！？!?．,.")
GAP_BREAK = 1.5       # seconds of silence that always ends a segment
MAX_SEG_S = 25.0      # split very long sentences at a pause / comma
MIN_RUN_S, MIN_RUN_TOK = 1.0, 3   # a speaker run shorter than this inside a sentence is absorbed into its neighbour
SPK_SNAP_S = float(os.environ.get("ASR_SPK_SNAP_S", "0.4"))   # snap speaker splits to nearby pause/punctuation

model = proc = vad_model = vad_get_ts = None
LOAD_S = None
lock = threading.Lock()
PROGRESS = {}
STATS = {"rep_dropped": 0, "rep_redecoded": 0, "rep_split_rescued": 0}
DIAR = {"ready": False, "info": {}}
DIAR_URL = "http://127.0.0.1:9001"

def load_audio(path):
    """-> float32 mono 16 kHz. wav/flac via soundfile, anything else (m4a, mp3, ...) via ffmpeg."""
    try:
        a, sr = sf.read(path, dtype="float32", always_2d=True); a = a.mean(1)
        if sr == SR: return np.ascontiguousarray(a)
    except Exception:
        pass
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()

def load_model(model_id):
    # load from the local snapshot directory: loading by repo id + revision silently falls back to the wrong
    # alignment_tokenizer (root vocab) and word timestamps then fail with "targets values must be less than the CTC dimension"
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    path = snapshot_download(model_id, revision=MODEL_REV, local_files_only=True)
    p = AutoProcessor.from_pretrained(path)
    assert len(p.alignment_tokenizer) != len(p.tokenizer), "alignment_tokenizer not loaded"
    m = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    return p, m

def load_vad():
    """Load bundled offline Silero VAD if enabled and installed; returns (model, get_speech_timestamps) or (None, None)."""
    if not USE_VAD:
        return None, None
    try:
        from silero_vad import load_silero_vad, get_speech_timestamps
        return load_silero_vad(), get_speech_timestamps
    except Exception as e:
        print("silero-vad unavailable, falling back to energy chunking:", e, flush=True)
        return None, None

def _cr(t):
    b = t.encode()
    return len(b) / max(1, len(zlib.compress(b))) if len(b) >= 60 else 1.0

def _max_win_cr(t, win=REP_WIN_CHARS, step=25):
    """Max compression ratio across the whole string and sliding windows (catches partial-chunk loops)."""
    m = _cr(t)
    if len(t) > win:
        for i in range(0, len(t) - win + 1, step):
            m = max(m, _cr(t[i:i + win]))
        m = max(m, _cr(t[-win:]))
    return m

_INLINE_LOOP_RE = re.compile(r"(.{1,40}?)\1{3,}")
_TRAILING_PUNC_RE = re.compile(r"([、。！？!?.,…・\s]+)$")

def _is_word_unit(u):
    return any(c.isalpha() or ("\u3040" <= c <= "\u30ff") or ("\u4e00" <= c <= "\u9fff") for c in u)

def _has_inline_loop(t, min_chars=16):
    """True if t contains any word-bearing unit (1-40 chars) repeated >= 4 times spanning >= min_chars."""
    for m in _INLINE_LOOP_RE.finditer(t):
        if len(m.group(0)) >= min_chars and _is_word_unit(m.group(1)):
            return True
    return False

def _is_loop(t, cr_thresh=REP_CR):
    return bool(t) and (_max_win_cr(t) > cr_thresh or _has_inline_loop(t))

def _cut_tail_loop(t, min_rep=4, min_len=16):
    """Remove a repetition loop at the end of t, tolerating trailing punctuation and a partial final copy."""
    if not t:
        return t
    m_punc = _TRAILING_PUNC_RE.search(t)
    trail_punc = m_punc.group(1) if m_punc else ""
    core = t[:m_punc.start()] if m_punc else t
    best = None   # (cut_end_index, removed_len)
    max_partial = min(12, len(core))
    for p in range(0, max_partial + 1):
        base = core[:len(core) - p]
        rem = core[len(core) - p:]
        for u in range(1, 61):
            if len(base) < u * min_rep:
                break
            unit = base[-u:]
            if p and (p >= u or not unit.startswith(rem)):
                continue
            if not _is_word_unit(unit):
                continue
            k = 1
            while len(base) >= (k + 1) * u and base[len(base) - (k + 1) * u:len(base) - k * u] == unit:
                k += 1
            total = k * u + p
            if k >= min_rep and total >= min_len:
                if best is None or total > best[1]:
                    best = (len(base) - k * u + u, total)
    if not best:
        return t
    trimmed = core[:best[0]].rstrip("、, 　")
    keep_punc = "".join(c for c in trail_punc if c in SENT_END)[:1]
    if keep_punc and trimmed and trimmed[-1] not in SENT_END:
        trimmed += keep_punc
    return trimmed

def _trim_loops(t):
    """Trim tail loops (with trailing punctuation / partial copy) first, then any inline repetition runs."""
    if not t:
        return t
    t = _cut_tail_loop(t)
    def _repl(m):
        if len(m.group(0)) >= 20 and _is_word_unit(m.group(1)):
            return m.group(1)
        return m.group(0)
    return _INLINE_LOOP_RE.sub(_repl, t)

def _sub(inp, idx, n):
    """the rows idx of every per-chunk tensor in a processor output."""
    out = {}
    for k, v in inp.items():
        if k == "audio_chunk_index": continue
        out[k] = v[idx] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n else v
    return out

def _quiet_cut(audio, lo, hi, win_ms=250):
    """Sample index of the quietest sliding window (default 250 ms) in audio[lo:hi].
    A 250 ms window avoids slicing inside Japanese geminate/plosive closures (50-100 ms)."""
    lo = max(0, int(lo)); hi = min(len(audio), int(hi))
    seg = audio[lo:hi]
    win = max(800, int(SR * win_ms / 1000))
    hop = max(160, win // 4)
    if len(seg) < win + hop:
        return hi
    sq = seg.astype(np.float64) ** 2
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, len(seg) - win + 1, hop)
    en = (cs[starts + win] - cs[starts]) / win
    best = int(starts[int(np.argmin(en))])
    return lo + best + win // 2

def _split_long_span(audio, s, e, max_samples):
    """Split a single continuous [s, e) span into chunks <= max_samples at quiet 250 ms windows."""
    out = []
    while e - s > max_samples:
        lo = s + int(max_samples * 0.65)
        hi = s + max_samples
        cut = _quiet_cut(audio, lo, hi, win_ms=250)
        if cut <= s + SR // 2 or cut >= e - SR // 4:
            cut = s + max_samples
        out.append((s, cut))
        s = cut
    if e - s >= SR // 10:
        out.append((s, e))
    return out

def vad_chunks(audio):
    """Split 16 kHz mono audio into speech-aligned (start_sample, end_sample) chunks <= MAX_CHUNK_S.
    Uses offline Silero VAD when available so non-speech/silence is skipped and cuts land on real pauses."""
    n = len(audio)
    max_s = int(MAX_CHUNK_S * SR)
    if n < SR // 10:
        return []
    if vad_model is None or vad_get_ts is None:
        return _split_long_span(audio, 0, n, max_s)
    raw_spans = vad_get_ts(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=SR,
        threshold=VAD_THRESHOLD,
        min_silence_duration_ms=VAD_MIN_SILENCE_MS,
        min_speech_duration_ms=200,
        speech_pad_ms=int(VAD_PAD_S * 1000),
    )
    if not raw_spans:
        return []
    max_gap = int(VAD_MAX_GAP_S * SR)
    merged = []   # list of [s, e]
    for sp in raw_spans:
        s = max(0, int(sp["start"])); e = min(n, int(sp["end"]))
        if e - s < SR // 10:
            continue
        if merged:
            ps, pe = merged[-1]
            # Merge into current chunk if within max duration and separated by a short pause (or overlapping padding)
            if e - ps <= max_s and s - pe <= max_gap:
                merged[-1][1] = max(pe, e)
                continue
            # Avoid duplicating speech when speech_pad_ms causes overlap across a chunk boundary
            if s < pe:
                mid = (pe + s) // 2
                merged[-1][1] = mid
                s = mid
        merged.append([s, e])
    chunks = []
    for s, e in merged:
        if e - s >= SR // 10:
            chunks.extend(_split_long_span(audio, s, e, max_s))
    return chunks

def _align_chunk_text(text, al_chunks, chunk_dur):
    """Map CTC-aligned pieces (which omit punctuation/symbols) back onto one chunk's decoded text.
    Per-chunk scoping + bounded lookahead prevents a single mismatch from cascade-skipping the rest."""
    al = [(w["text"], float(w["timestamp"][0]), float(w["timestamp"][1] if w["timestamp"][1] is not None else w["timestamp"][0]))
          for w in al_chunks if w.get("text")]
    toks = []; i = 0
    for idx, (piece, st, en) in enumerate(al):
        j = text.find(piece, i)
        if j < 0:
            continue
        if j - i > 24:
            # Allow re-syncing past a longer non-aligned span (digits/symbols/trimmed region) if the next piece also matches
            if j - i > 96:
                continue
            if idx + 1 < len(al):
                nxt = text.find(al[idx + 1][0], j + len(piece))
                if nxt < 0 or nxt - (j + len(piece)) > 24:
                    continue
        gap = text[i:j]
        if gap and toks:
            toks[-1] = (toks[-1][0] + gap, toks[-1][1], toks[-1][2])
            gap = ""
        toks.append((gap + piece, st, en))
        i = j + len(piece)
    if i < len(text):
        rest = text[i:]
        if toks:
            toks[-1] = (toks[-1][0] + rest, toks[-1][1], toks[-1][2])
        else:
            toks.append((rest, 0.0, chunk_dur))
    return toks

def _decode_batch(seqs):
    res = proc.decode(seqs, skip_special_tokens=True)
    return [res.strip()] if isinstance(res, str) else [t.strip() for t in res]

# ---------------- ASR with token timestamps ----------------
@torch.inference_mode()
def asr_batch(audio, spans, depth=0):
    """One batched generate call over speech spans [(s, e), ...] -> list of (piece, abs_start, abs_end).
    Each span is <= MAX_CHUNK_S (<35 s) so the processor produces one row per span without energy re-splitting."""
    if not spans:
        return []
    segs = [audio[s:e] for s, e in spans]
    n_chunks = len(segs)
    req_kwargs = {"language": "ja"}
    if TRANSCRIPT_MODE in ("clean", "verbatim"):
        req_kwargs["transcript_mode"] = TRANSCRIPT_MODE
    inp = proc.apply_transcription_request(segs, **req_kwargs).to(model.device, dtype=model.dtype)
    budgets = [int(min(2048, max(64, TOK_PER_S * (len(seg) / SR + 1.0)))) for seg in segs]
    mnt = max(budgets)
    out = model.generate(**inp, return_alignment_logits=True, max_new_tokens=mnt)
    texts = _decode_batch(out.sequences)
    pad = proc.tokenizer.pad_token_id
    prompt_len = inp["decoder_input_ids"].shape[1] if "decoder_input_ids" in inp else 0
    gen_ids = out.sequences[:, prompt_len:]
    gen_len = (gen_ids != pad).sum(1).tolist() if pad is not None else [gen_ids.shape[1]] * n_chunks
    bad = [i for i, t in enumerate(texts) if t and (_is_loop(t, REP_CR) or gen_len[i] >= budgets[i])]
    if bad:   # greedy decoding looped or hit budget: re-decode with beam search + gentle anti-repetition constraints
        STATS["rep_redecoded"] = STATS.get("rep_redecoded", 0) + len(bad)
        sub = _sub(inp, torch.tensor(bad, device=inp["input_features"].device), n_chunks)
        retry_mnt = max(budgets[i] for i in bad)
        g2 = model.generate(
            **sub,
            num_beams=4,
            max_new_tokens=retry_mnt,
            repetition_penalty=RETRY_REP_PENALTY,
            no_repeat_ngram_size=RETRY_NO_REPEAT_NGRAM,
        )
        g2 = g2.sequences if hasattr(g2, "sequences") else g2
        for i, t in zip(bad, _decode_batch(g2)):
            texts[i] = t
    keep = [""] * n_chunks
    split_toks = {}
    for i, t in enumerate(texts):
        s, e = spans[i]
        trimmed = _trim_loops(t)
        collapsed = bool(t) and len(t) >= 30 and len(trimmed) < len(t) * 0.5
        still_bad = bool(trimmed) and (_max_win_cr(trimmed) > DROP_CR or _has_inline_loop(trimmed))
        if still_bad or collapsed:
            # Before dropping or keeping a tiny stub from a collapsed loop, split at a 250 ms quiet window and retry once
            if depth == 0 and (e - s) >= int(6.0 * SR):
                cut = _quiet_cut(audio, s + int((e - s) * 0.35), s + int((e - s) * 0.65), win_ms=250)
                if cut > s + SR and e - cut > SR:
                    rescued = asr_batch(audio, [(s, cut), (cut, e)], depth=1)
                    if rescued:
                        STATS["rep_split_rescued"] = STATS.get("rep_split_rescued", 0) + 1
                        split_toks[i] = rescued
                        continue
            if still_bad or (collapsed and len(trimmed) < 8):
                STATS["rep_dropped"] += 1
                keep[i] = ""
                continue
        keep[i] = trimmed
    ts_list = None
    if any(keep):
        ts_list = proc.align_word_timestamps(keep, out.alignment_logits, inp["attention_mask"], language="ja")
        if isinstance(ts_list, dict):
            ts_list = [ts_list]
    toks = []
    for i, (s, e) in enumerate(spans):
        if i in split_toks:
            toks.extend(split_toks[i])
            continue
        if not keep[i]:
            continue
        off = s / SR
        al_chunks = ts_list[i].get("chunks", []) if ts_list and i < len(ts_list) else []
        ctoks = _align_chunk_text(keep[i], al_chunks, (e - s) / SR)
        toks.extend((p, off + a, off + b) for p, a, b in ctoks)
    return toks

def asr_tokens(audio, req=None):
    """-> list of (piece, start, end) in absolute seconds, and list of batch texts."""
    spans = vad_chunks(audio)
    if not spans:
        if req:
            PROGRESS[req] = round(len(audio) / SR, 2)
        return [], []
    toks, texts = [], []
    for i in range(0, len(spans), BATCH_CHUNKS):
        batch = spans[i:i + BATCH_CHUNKS]
        g = asr_batch(audio, batch)
        toks.extend(g)
        texts.append("".join(p for p, _, _ in g))
        if req:
            PROGRESS[req] = round(batch[-1][1] / SR, 2)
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
    """split tokens into sentence-like groups: after 。！？, at long pauses, and at pauses (or commas if very long)."""
    out, cur = [], []
    for i, t in enumerate(toks):
        cur.append(t)
        end_here = False
        piece = t[0].rstrip()
        if piece and piece[-1] in SENT_END: end_here = True
        if i + 1 < len(toks):
            gap = toks[i + 1][1] - t[2]
            dur = cur[-1][2] - cur[0][1]
            if gap > GAP_BREAK: end_here = True
            elif dur > MAX_SEG_S * 0.6 and gap > 0.45: end_here = True
            elif dur > MAX_SEG_S and (gap > 0.25 or piece.endswith("、")): end_here = True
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
    # Snap speaker transitions to a nearby pause or punctuation so diarization jitter does not slice mid-word
    for m in range(len(runs) - 1):
        idx = runs[m][2]
        lo = max(runs[m][1] + 1, idx - 4)
        hi = min(runs[m + 1][2] - 1, idx + 4)
        ref_t = sent[idx][1]
        best_idx, best_score = idx, 0.0
        for c in range(lo, hi + 1):
            if abs(sent[c][1] - ref_t) > SPK_SNAP_S:
                continue
            gap = max(0.0, sent[c][1] - sent[c - 1][2])
            prev_p = sent[c - 1][0].rstrip()
            punc = 1.0 if (prev_p and prev_p[-1] in SNAP_PUNCT) else 0.0
            if gap < 0.20 and not punc:
                continue
            score = (2.0 if punc else 0.0) + min(gap, 1.0) * 2.0 - abs(c - idx) * 0.15
            if score > best_score:
                best_score, best_idx = score, c
        if best_idx != idx:
            runs[m][2] = best_idx
            runs[m + 1][1] = best_idx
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
    return {
        "ok": True,
        "model": MODEL_ID,
        "transcript_mode": TRANSCRIPT_MODE,
        "vad_ready": vad_model is not None,
        "rep_dropped": STATS["rep_dropped"],
        "rep_redecoded": STATS.get("rep_redecoded", 0),
        "rep_split_rescued": STATS.get("rep_split_rescued", 0),
        "load_s": LOAD_S,
        "diar_ready": DIAR["ready"],
        "diar_model": DIAR.get("model") or DIAR["info"].get("model"),
        "diar_info": DIAR["info"],
    }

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
        audio = load_audio(f.name)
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
    proc, model = load_model("CohereLabs/cohere-transcribe-2.0")   # the status page reads the model id from this call
    vad_model, vad_get_ts = load_vad()
    LOAD_S = round(time.time() - t0, 1)
    try:  # warm up CUDA kernels (incl. the timestamp path) so the first real request is fast
        w2 = np.zeros(SR * 2, dtype=np.float32)
        w25 = (np.random.randn(SR * 25) * 0.01).astype(np.float32)
        asr_batch(w2, [(0, len(w2))]); asr_batch(w25, [(0, len(w25))])
        if vad_model is not None:
            vad_chunks(w25)
    except Exception as e:
        print("warmup skipped:", e, flush=True)
    STATS.update(rep_dropped=0, rep_redecoded=0, rep_split_rescued=0)
    uvicorn.run(app, host="127.0.0.1", port=9000, log_level="warning")
