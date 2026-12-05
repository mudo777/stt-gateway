"""Runs INSIDE the Colab runtime in its own venv (newer NeMo). Tiny HTTP service on 127.0.0.1:9001.
Primary model nvidia/Nemotron-3-Diarization (8 speakers); no fallback model (if it cannot load, the gateway returns segments without speakers).
GET /health -> {ready, model, load_s, error}     POST /diarize  {"path": "/tmp/x.wav"} -> {"segments": ["start end speaker_N", ...], "model": ..., "elapsed": s}
"""
import json, os, sys, time, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

MODELS = os.environ.get("DIAR_MODELS", "nvidia/Nemotron-3-Diarization").split(",")
S = {"ready": False, "model": None, "load_s": None, "error": None}
M = None

def load():
    global M
    from nemo.collections.asr.models import SortformerEncLabelModel
    errs = []
    for name in MODELS:
        t = time.time()
        try:
            m = SortformerEncLabelModel.from_pretrained(name, map_location="cuda").eval()
            if "Nemotron" in name:   # streaming settings suggested on the model card
                sm = m.sortformer_modules
                sm.chunk_len = 340; sm.chunk_right_context = 40; sm.fifo_len = 40; sm.spkcache_update_period = 300
                sm._check_streaming_parameters() if hasattr(sm, "_check_streaming_parameters") else m._check_streaming_parameters()
            # warm-up so the first real request is quick
            import numpy as np, soundfile as sf, tempfile
            with tempfile.TemporaryDirectory() as d:
                for secs in (3, 330):   # different lengths so the first real file does not pay one-time kernel setup
                    p = os.path.join(d, f"w{secs}.wav"); sf.write(p, (np.random.randn(16000 * secs) * 0.05).astype("float32"), 16000)
                    m.diarize(audio=[p], batch_size=1, verbose=False)
            M = m; S.update(ready=True, model=name, load_s=round(time.time() - t, 1), error="; ".join(errs) or None)
            print("diarizer ready:", name, S["load_s"], flush=True); return
        except Exception as e:
            traceback.print_exc(); errs.append(f"{name}: {type(e).__name__}: {str(e)[:150]}")
    S.update(error="; ".join(errs))

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self._send(200, S)
    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            if not S["ready"]: return self._send(503, {"error": S["error"] or "not ready"})
            t = time.time(); out = M.diarize(audio=[req["path"]], batch_size=1, verbose=False)
            self._send(200, {"segments": list(out[0]), "model": S["model"], "elapsed": round(time.time() - t, 3)})
        except Exception as e:
            traceback.print_exc(); self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})

if __name__ == "__main__":
    import threading
    srv = HTTPServer(("127.0.0.1", 9001), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()   # /health answers while the model loads
    load()
    threading.Event().wait()
