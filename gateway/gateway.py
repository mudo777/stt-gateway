#!/usr/bin/env python3
"""OpenAI-compatible STT gateway: spins up a Colab L4 runtime on demand running Cohere Transcribe 2.0 (2B).

Transports to the runtime:
  ts   (primary)  runtime joins the tailnet (userspace networking + `tailscale serve`), gateway POSTs audio directly.
  exec (fallback) audio is pushed through the Colab MCP execute_code tool (base64, chunked).
"""
import asyncio, subprocess, threading, base64, concurrent.futures, io, json, logging, logging.handlers, math, os, re, secrets, socket, sys, time, uuid
import requests
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from google.oauth2.credentials import Credentials
import google.auth.transport.requests as gr

def env(k, d): return os.environ.get(k, d)
# HOME: data directory (state, logs, jobs, outbox, caches, credential files). Defaults to this script's directory.
HOME = os.path.abspath(env("STT_GATEWAY_HOME", os.path.dirname(os.path.abspath(__file__))))
# SRC_DIR: where runtime_server.py / diar_worker.py live (pushed to the Colab runtime). Defaults to ../runtime next to this script.
SRC_DIR = os.path.abspath(env("STT_RUNTIME_SRC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")))
# API key: env STT_API_KEY, or a file named "api_key" in HOME.
API_KEY = env("STT_API_KEY", "") or open(os.path.join(HOME, "api_key")).read().strip()
OAUTH = os.path.join(HOME, "colab_oauth.json")
TS_KEY_FILE = os.path.join(HOME, "ts_colab_authkey")
QUOTA_PROJECT = env("COLAB_QUOTA_PROJECT", "")   # your Google Cloud project ID (used as x-goog-user-project)
ACCEL = env("STT_ACCEL", "L4")
IDLE_TIMEOUT = float(env("STT_IDLE_TIMEOUT", "600"))
KEEPALIVE_S = float(env("STT_KEEPALIVE_S", "360"))
CREATE_RETRY_S = float(env("STT_CREATE_RETRY_S", "300"))
CREATE_BACKOFF = (15, 30, 60)
PORT = int(env("STT_PORT", "8090"))
TS_TAG = env("STT_TS_TAG", "tag:colab")                  # tailnet tag the Colab runtime advertises (must be allowed by your tailnet ACL / authkey)
TS_HOST_PREFIX = env("STT_TS_HOST_PREFIX", "colab-stt-")   # hostname prefix of the ephemeral runtime node
BIND = [h for h in env("STT_BIND", "127.0.0.1").split(",") if h]   # comma-separated listen addresses, e.g. your Tailscale IP
CLEANUP_ORPHANS = env("STT_CLEANUP_ORPHANS", "1") == "1"
KEEP_RUNTIME_ON_STOP = env("STT_KEEP_RUNTIME_ON_STOP", "0") == "1"
ADOPT_RUNTIME = env("STT_ADOPT_RUNTIME", "0") == "1"
RUNTIME_STATE = os.path.join(HOME, "runtime_state.json")
OUTBOX_DIR = os.path.join(HOME, "outbox")
FORCE_TRANSPORT = env("STT_TRANSPORT", "")   # "", "ts" or "exec"
DIARIZE = env("STT_DIARIZE", "1") == "1"
JOBS_DIR = os.path.join(HOME, "jobs")
JOB_RETENTION_S = float(env("STT_JOB_RETENTION_S", str(7 * 86400)))
MAX_BYTES = int(env("STT_MAX_BYTES", str(200 * 1024 * 1024)))
CHUNK_RAW = 360_000          # raw bytes per execute_code call (~480KB base64; >~1MB fails)
RT_PORT = 9000
EXEC_GAP = float(env('STT_EXEC_GAP', '2.0'))   # min seconds between execute_code calls

os.makedirs(os.path.join(HOME, "logs"), exist_ok=True)
log = logging.getLogger("stt")
log.setLevel(logging.INFO)
_fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
for h in (logging.handlers.RotatingFileHandler(os.path.join(HOME, "logs", "gateway.log"), maxBytes=5_000_000, backupCount=3),
          logging.StreamHandler(sys.stdout)):
    h.setFormatter(_fmt); log.addHandler(h)

RUNTIME_SERVER_SRC = open(os.path.join(SRC_DIR, "runtime_server.py")).read()
DIAR_WORKER_SRC = open(os.path.join(SRC_DIR, "diar_worker.py")).read()

# ---------------- Colab API ----------------
class Colab:
    def __init__(self):
        self._creds = None
        self._tl = threading.Lock()
    def token(self):
        with self._tl:   # several pool threads may hit an expired token at once: refresh only once
            if self._creds is None:
                self._creds = Credentials.from_authorized_user_info(json.load(open(OAUTH)))
            if not self._creds.valid:
                self._creds.refresh(gr.Request())
            return self._creds.token
    def call(self, tool, args=None, timeout=700):
        h = {"Authorization": "Bearer " + self.token(), "content-type": "application/json",
             "accept": "application/json, text/event-stream", "x-goog-user-project": QUOTA_PROJECT}
        r = requests.post("https://colaboratory.googleapis.com/mcp", headers=h, timeout=timeout,
                          json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args or {}}})
        t = r.text
        if "data:" in t:
            t = [l[5:] for l in t.split("\n") if l.startswith("data:")][-1]
        try:
            res = json.loads(t)
        except Exception:
            raise RuntimeError(f"colab {tool}: HTTP {r.status_code} {r.text[:200]}")
        if "error" in res:
            raise RuntimeError(f"colab {tool}: {json.dumps(res['error'])[:300]}")
        res = res["result"]
        if res.get("isError"):
            raise RuntimeError(f"colab {tool}: {json.dumps(res.get('content'))[:300]}")
        return res.get("structuredContent", res)
    def create(self):
        return self.call("create_runtime", {"requestId": str(uuid.uuid4()), "runtime": {"runtimeSpec": {
            "variant": "VARIANT_GPU", "accelerator": ACCEL, "shape": "SHAPE_STANDARD"}}})
    def list(self): return self.call("list_runtimes").get("runtimes", [])
    def delete(self, name): return self.call("delete_runtime", {"name": name})
    _rl = threading.Lock(); _next = 0.0
    def _throttle(self, gap=EXEC_GAP):
        with Colab._rl:
            now = time.time(); wait = max(0.0, Colab._next - now)
            Colab._next = max(now, Colab._next) + gap
        if wait: time.sleep(wait)
    def run_py(self, name, code, timeout=700, session=None):
        # Colab enforces "Execute Code requests per minute per user"; pace calls and back off on quota errors.
        for attempt in range(10):
            self._throttle()
            try:
                args = {"session": session, "executionId": str(uuid.uuid4()), "code": code} if session else {"runtime": name, "code": code}
                r = self.call("execute_code", args, timeout=timeout)
                break
            except RuntimeError as e:
                if "Quota exceeded" not in str(e) or attempt == 9: raise
                log.warning("execute_code quota hit; backing off 20s")
                time.sleep(20)
        return r.get("stdout", ""), r.get("stderr", ""), r
    def run_sh(self, name, script, timeout=700):
        code = ("import subprocess\nr=subprocess.run(['bash','-lc',%r],capture_output=True,text=True)\n"
                "print(r.stdout[-6000:].encode('ascii','replace').decode());"
                "print(r.stderr[-2000:].encode('ascii','replace').decode());print('EXIT',r.returncode)") % script
        out, err, _ = self.run_py(name, code, timeout)
        return out

colab = Colab()

# ---------------- runtime lifecycle ----------------
class Runtime:
    def __init__(self, name):
        self.name = name
        self.transport = "exec"
        self.url = None           # http://<tailscale ip>:9000 for ts transport
        self.token = secrets.token_hex(16)
        self.created = time.time()
        self.ready_s = None
        self.last_keepalive = time.time()
        self.ka_session = None

STATE = {"rt": None, "inflight": 0, "last_used": time.time(), "lock": None, "last_error": None, "requests": 0, "fail_at": 0.0}
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16)
UPLOAD_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=3)   # exec-transport chunk uploads (paced by _throttle anyway)
async def aio(fn, *a): return await asyncio.get_running_loop().run_in_executor(POOL, fn, *a)

BOOTSTRAP = r"""#!/bin/bash
# runs inside the Colab runtime, detached. Everything in parallel; markers in /content/*.done
cd /content
# ASR: Cohere Transcribe 2.0 (transformers main, pinned commit; model revision pinned too)
( uv venv -q --python 3.12 /content/cenv \
  && uv pip install -q --python /content/cenv/bin/python "transformers[torch,audio] @ git+https://github.com/huggingface/transformers@62de98cebec5c711df6a4286c052b12419661d11" fastapi uvicorn soundfile silero-vad \
  && echo ok > /content/env.done ) > /content/env.log 2>&1 || echo fail > /content/env.done &
( python3 -c "from huggingface_hub import snapshot_download as s; s('CohereLabs/cohere-transcribe-2.0', revision='48365bd792a8542f8a833ee468c261106a9dc80d')" && echo ok > /content/model.done ) > /content/model.log 2>&1 || echo fail > /content/model.done &
if [ "$DIARIZE" = 1 ]; then
# diarizer: own venv with the newer NeMo that Nemotron-3-Diarization needs (pinned commit); worker starts as soon as it is installed
( uv venv -q --python 3.12 /content/nvenv && mkdir -p /content/Speech && cd /content/Speech && git init -q && git remote add origin https://github.com/NVIDIA-NeMo/Speech.git \
  && git fetch -q --depth 1 origin 4dcbbd3ddb20e7c31ea3c453ddda791f69c82d7f && git checkout -q FETCH_HEAD \
  && uv pip install -q --python /content/nvenv/bin/python "/content/Speech[asr]" \
  && /content/nvenv/bin/python -c "from huggingface_hub import snapshot_download as s; s('nvidia/Nemotron-3-Diarization', allow_patterns=['*.nemo','*.json'])" \
  && echo ok > /content/nv.done ) > /content/nv.log 2>&1 || echo fail > /content/nv.done &
( while [ ! -f /content/nv.done ]; do sleep 0.5; done; if [ "$(cat /content/nv.done)" = ok ]; then cd /content && nohup /content/nvenv/bin/python /content/diar_worker.py > /content/diar_worker.log 2>&1; fi ) &
fi
if [ -n "$TS_AUTHKEY" ]; then
( T=$(curl -fsS 'https://pkgs.tailscale.com/stable/?mode=json' | python3 -c "import sys,json;print(json.load(sys.stdin)['Tarballs']['amd64'])") \
  && curl -fsSL https://pkgs.tailscale.com/stable/$T | tar xz -C /tmp \
  && cp /tmp/tailscale_*/tailscale /tmp/tailscale_*/tailscaled /usr/local/bin/ \
  && { nohup tailscaled --tun=userspace-networking --state=mem: --socket=/tmp/ts.sock > /content/tailscaled.log 2>&1 & } \
  && sleep 2 \
  && tailscale --socket=/tmp/ts.sock up --authkey="$TS_AUTHKEY" --hostname="$TS_HOST" --advertise-tags="$TS_TAG" --accept-dns=false --timeout=60s \
  && tailscale --socket=/tmp/ts.sock serve --bg --tcp=9000 tcp://127.0.0.1:9000 && echo ok > /content/ts.done ) > /content/ts.log 2>&1 || echo fail > /content/ts.done &
fi
# start the ASR server as soon as env + model are ready (and the pushed triton cache is in place, max 45s)
while [ ! -f /content/env.done ] || [ ! -f /content/model.done ]; do sleep 0.5; done
if [ -n "$WAIT_TRITON" ]; then
  for i in $(seq 90); do [ -f /content/triton.ok ] && break; sleep 0.5; done
  # still missing: take the claim so a late push will not unpack into the cache while the server reads it;
  # if the push already holds the claim it is copying right now, so wait for it to finish
  if [ ! -f /content/triton.ok ] && ! mkdir /content/triton.claim 2>/dev/null; then
    for i in $(seq 120); do [ -f /content/triton.ok ] && break; sleep 0.5; done
  fi
fi
if [ "$(cat /content/env.done)" = ok ] && [ "$(cat /content/model.done)" = ok ]; then
  cd /content && HF_HUB_OFFLINE=1 nohup /content/cenv/bin/python /content/runtime_server.py > /content/runtime_server.log 2>&1 &
fi
wait
"""

TRITON = os.path.join(HOME, "cache", "triton.tgz")   # compiled Triton/CUDA kernels from a warmed runtime (master copy in Drive)

def fetch_triton_from_drive():
    """Download triton.tgz from the Drive cache folder (created by this app) if we do not have it locally."""
    if os.path.exists(TRITON): return
    folder = env('STT_DRIVE_FOLDER_ID', '')
    if not folder: return   # optional cache; disabled unless STT_DRIVE_FOLDER_ID is set
    try:
        h = {"Authorization": "Bearer " + colab.token(), "x-goog-user-project": QUOTA_PROJECT}
        q = f"name='triton.tgz' and '{folder}' in parents and trashed=false"
        fl = requests.get("https://www.googleapis.com/drive/v3/files", headers=h, params={"q": q, "fields": "files(id,size)"}, timeout=30).json().get("files", [])
        if not fl: log.warning("triton cache not found in Drive"); return
        r = requests.get(f"https://www.googleapis.com/drive/v3/files/{fl[0]['id']}", headers=h, params={"alt": "media"}, timeout=120)
        r.raise_for_status()
        os.makedirs(os.path.dirname(TRITON), exist_ok=True)
        open(TRITON + ".part", "wb").write(r.content); os.replace(TRITON + ".part", TRITON)
        log.info("triton cache downloaded from Drive (%d bytes)", len(r.content))
    except Exception as e:
        log.warning("triton cache download failed: %s", e)

TRITON_HEAD = 350_000   # first bytes travel inside the launch call; the rest follows in one more call (CPU is still idle then; later calls get slow)

def triton_split():
    raw = open(TRITON, "rb").read()
    return raw[:TRITON_HEAD], raw[TRITON_HEAD:]

# unpack into a staging dir, then copy into place only if the bootstrap has not already started the ASR server without it
TRITON_INSTALL = ("cd /content && cat triton.part* > triton.tgz && mkdir -p triton_stage && tar -xzf triton.tgz -C triton_stage"
                  " && if mkdir triton.claim 2>/dev/null; then cp -a triton_stage/. /root/ && touch triton.ok && echo installed; else echo late-skipped; fi")

def push_triton(name, rest):
    """Send the cached Triton kernels into the runtime (small: ~700KB) so the first inference needs no JIT compile."""
    try:
        t0 = time.time(); step = 330_000
        parts = [rest[i:i + step] for i in range(0, len(rest), step)]
        for i, p in enumerate(parts):
            last = i == len(parts) - 1
            code = f"import base64;open('/content/triton.part{i + 1:03d}','wb').write(base64.b64decode('{base64.b64encode(p).decode()}'))\n"
            if last:
                code += (f"import subprocess;r=subprocess.run(['bash','-c',{TRITON_INSTALL!r}],capture_output=True,text=True)\n"
                         "print(r.stdout.strip(),'EXIT',r.returncode)")
            else: code += "print('ok')"
            out, _, _ = colab.run_py(name, code)
        if not parts: out = colab.run_sh(name, TRITON_INSTALL)
        log.info("runtime %s: triton cache pushed (%.0fs)%s", name, time.time() - t0, " but too late; server started without it" if "late-skipped" in out else "")
    except Exception as e:
        log.warning("runtime %s: triton cache push failed: %s", name, e)
        try: colab.run_sh(name, "touch /content/triton.ok")
        except Exception: pass

def peer_ip(host):
    """IP of the tailnet peer with this hostname, from the local tailscale daemon (None if not visible yet)."""
    try:
        r = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=10)
        for p in json.loads(r.stdout).get("Peer", {}).values():
            if p.get("HostName") == host and p.get("TailscaleIPs"): return p["TailscaleIPs"][0]
    except Exception: pass
    return None

def setup_runtime(rt: Runtime):
    t0 = time.time()
    n = rt.name
    use_ts = os.path.exists(TS_KEY_FILE) and FORCE_TRANSPORT != "exec"
    key = open(TS_KEY_FILE).read().strip() if use_ts else ""
    host = TS_HOST_PREFIX + secrets.token_hex(3)
    log.info("runtime %s: starting setup (ts=%s host=%s)", n, use_ts, host)
    # One execute_code call launches the detached bootstrap (kernel start is slow, so keep calls few).
    head, rest = triton_split() if os.path.exists(TRITON) else (b"", b"")
    asr_env = {k: v for k, v in os.environ.items() if k.startswith("ASR_") and v != ""}
    code = ("import os,subprocess,base64\n"
            + (f"open('/content/triton.part000','wb').write(base64.b64decode('{base64.b64encode(head).decode()}'))\n" if head else "") +
            f"open('/content/runtime_server.py','w').write({RUNTIME_SERVER_SRC!r})\n"
            f"open('/content/diar_worker.py','w').write({DIAR_WORKER_SRC!r})\n"
            f"open('/content/bootstrap.sh','w').write({BOOTSTRAP!r})\n"
            f"env=dict(os.environ,**{asr_env!r},DIARIZE={'1' if DIARIZE else '0'!r},RT_TOKEN={rt.token!r},TS_AUTHKEY={key!r},TS_HOST={host!r},TS_TAG={TS_TAG!r},WAIT_TRITON={'1' if os.path.exists(TRITON) else ''!r})\n"
            "subprocess.Popen(['bash','/content/bootstrap.sh'],env=env,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)\n"
            "print('launched')")
    out, _, _ = colab.run_py(n, code)
    if "launched" not in out: raise RuntimeError("bootstrap launch failed: " + out[-300:])
    log.info("runtime %s: bootstrap launched (%.0fs)", n, time.time() - t0)
    if os.path.exists(TRITON): POOL.submit(push_triton, n, rest)
    # Wait for the ASR server. Preferred: poll its /health over the tailnet (no execute_code quota used).
    # Every 20s also look at the runtime's own status via execute_code, to detect failures / fall back.
    deadline = time.time() + 420
    last_exec = time.time(); local_ok_at = None; ts_failed = not use_ts
    rt.transport = "exec"; rt.url = None
    while time.time() < deadline:
        if not ts_failed:
            if rt.url is None:
                ip = peer_ip(host)
                if ip: rt.url = f"http://{ip}:{RT_PORT}"; log.info("runtime %s: tailnet peer %s at %s (%.0fs)", n, host, ip, time.time() - t0)
            if rt.url:
                try:
                    if requests.get(rt.url + "/health", timeout=3).status_code == 200:
                        rt.transport = "ts"; break
                except Exception: pass
        if time.time() - last_exec > 20:
            last_exec = time.time()
            out = colab.run_sh(n, f"for f in env model ts; do echo $f=$(cat /content/$f.done 2>/dev/null); done; echo health=$(curl -s -m 3 localhost:{RT_PORT}/health)")
            st = dict(l.split("=", 1) for l in out.split("\n") if "=" in l and l.split("=", 1)[0] in ("env", "model", "ts", "health"))
            if st.get("env") == "fail" or st.get("model") == "fail":
                raise RuntimeError("setup failed: " + colab.run_sh(n, "tail -5 /content/env.log /content/model.log")[-600:])
            if st.get("ts") == "fail" and not ts_failed:
                ts_failed = True; log.warning("runtime %s: tailscale setup failed: %s", n, colab.run_sh(n, "tail -4 /content/ts.log").replace(key, "***")[-300:])
            if '"ok":true' in st.get("health", ""):
                local_ok_at = local_ok_at or time.time()
                if ts_failed or time.time() - local_ok_at > 45:
                    if not ts_failed: log.warning("runtime %s: ASR ready but tailnet path unreachable; using exec transport", n)
                    break
        time.sleep(2)
    else:
        raise RuntimeError("runtime did not become ready: " + colab.run_sh(n, "tail -5 /content/runtime_server.log /content/env.log")[-500:])
    rt.last_keepalive = time.time()
    rt.ready_s = round(time.time() - t0, 1)
    log.info("runtime %s: ready in %.1fs transport=%s", n, rt.ready_s, rt.transport)

def create_and_setup():
    r = colab.create()
    name = r.get("name")
    if not name: raise RuntimeError("create_runtime returned no name: " + json.dumps(r)[:300])
    rt = Runtime(name)
    log.info("runtime created: %s", name)
    STATE["creating"] = name
    try:
        setup_runtime(rt)
        STATE["creating"] = None
    except Exception:
        STATE["creating"] = None
        try: colab.delete(name); log.info("runtime %s deleted after failed setup", name)
        except Exception as e: log.error("delete after failed setup: %s", e)
        raise
    return rt

def drop_runtime(rt: Runtime, why: str):
    try:
        colab.delete(rt.name); log.info("runtime %s deleted (%s)", rt.name, why)
    except Exception as e:
        log.error("delete %s failed: %s", rt.name, e)
    if STATE["rt"] is rt: STATE["rt"] = None
    try:
        if os.path.exists(RUNTIME_STATE): os.remove(RUNTIME_STATE)
    except OSError:
        pass

def save_runtime_state(rt: Runtime):
    """Persist enough to adopt the same runtime after a gateway restart. Mode 600."""
    if not rt or not rt.name:
        return
    data = {"name": rt.name, "token": rt.token, "url": rt.url, "transport": rt.transport,
            "created": getattr(rt, "created", None), "ready_s": rt.ready_s, "saved": time.time()}
    tmp = RUNTIME_STATE + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, RUNTIME_STATE)
    os.chmod(RUNTIME_STATE, 0o600)

def adopt_runtime():
    """Reconnect to a runtime saved in runtime_state.json. Returns Runtime or None. Does not create or delete."""
    if not os.path.exists(RUNTIME_STATE):
        return None
    try:
        st = json.load(open(RUNTIME_STATE))
    except Exception as e:
        log.warning("runtime state unreadable: %s", type(e).__name__); return None
    if not st.get("name") or not st.get("token"):
        return None
    rt = Runtime(st["name"])
    rt.token = st["token"]
    rt.url = st.get("url")
    rt.transport = st.get("transport") or ("ts" if rt.url else "exec")
    rt.created = st.get("created") or time.time()
    rt.ready_s = st.get("ready_s")
    if rt.transport == "ts" and rt.url and rt_alive(rt):
        log.info("runtime %s: adopted from state transport=%s", rt.name, rt.transport)
        return rt
    log.warning("runtime %s: state present but not healthy; not adopting", st.get("name"))
    return None

def enqueue_auday_json(*, raw_bytes=None, obj=None, filename=None, job_id=None):
    """Best-effort local copy of the JSON returned to Auday. Must never raise to the caller."""
    try:
        os.makedirs(OUTBOX_DIR, exist_ok=True)
        stem = os.path.splitext(os.path.basename(str(filename or "audio")))[0]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:80] or "audio"
        jid = "".join(c for c in str(job_id or uuid.uuid4().hex) if c.isalnum())[:64] or uuid.uuid4().hex[:16]
        name = "%s-%s.json" % (stem, jid)
        dest = os.path.join(OUTBOX_DIR, name)
        tmp = dest + ".tmp"
        if raw_bytes is not None:
            data = raw_bytes if isinstance(raw_bytes, (bytes, bytearray)) else str(raw_bytes).encode("utf-8")
        else:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
        log.info("outbox queued %s bytes=%d", name, len(data))
    except Exception as e:
        log.error("outbox write failed: %s", type(e).__name__)

def rt_alive(rt):
    for _ in range(2):
        try:
            if requests.get(rt.url + "/health", timeout=4).status_code == 200: return True
        except Exception: pass
    return False

def _is_not_found_err(e: Exception) -> bool:
    s = str(e).lower()
    return "not found" in s or "not_found" in s

async def create_runtime_with_retry() -> Runtime:
    t0 = time.time()
    deadline = t0 + max(0.0, CREATE_RETRY_S)
    attempt = 0
    while True:
        attempt += 1
        try:
            rt = await aio(create_and_setup)
            if attempt > 1:
                log.info("runtime %s: created after %d attempts (%.0fs)", rt.name, attempt, time.time() - t0)
            return rt
        except asyncio.CancelledError:
            raise
        except Exception as e:
            STATE["last_error"] = f"{time.strftime('%F %T')} setup: {e}"[:300]
            if CREATE_RETRY_S <= 0:
                raise
            wait = CREATE_BACKOFF[min(attempt - 1, len(CREATE_BACKOFF) - 1)]
            rem = deadline - time.time()
            if wait > rem:
                log.error("runtime setup failed after %d attempts (%.0fs): %s", attempt, time.time() - t0, e)
                raise
            log.warning("runtime setup attempt %d failed (retry in %.0fs, %.0fs left): %s", attempt, wait, rem, str(e)[:200])
            await asyncio.sleep(wait)

async def get_runtime() -> Runtime:
    async with STATE["lock"]:
        rt0 = STATE["rt"]
        if rt0 is not None and rt0.transport == "ts" and time.time() - STATE["last_used"] > 30 and not await aio(rt_alive, rt0):
            log.warning("runtime %s unreachable after idle; dropping it", rt0.name)
            await aio(drop_runtime, rt0, "unreachable")
        if STATE["rt"] is None:
            if STATE.get("fail_at") and time.time() - STATE["fail_at"] < 15:
                raise HTTPException(503, "runtime setup failed recently; retry shortly: " + str(STATE["last_error"])[:150])
            try:
                STATE["rt"] = await create_runtime_with_retry()
                STATE["fail_at"] = 0.0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.exception("runtime setup failed"); STATE["fail_at"] = time.time()
                STATE["last_error"] = f"{time.strftime('%F %T')} setup: {e}"[:300]
                raise HTTPException(502, "runtime setup failed: " + str(e)[:200])
        return STATE["rt"]

def transcribe_ts(rt, raw, ext, diarize=False, req="", read_timeout=240):
    # body as a file object: http.client then sends it in small blocks, so the 5 s connect timeout applies per block.
    # (with plain bytes it is ONE sendall() whose 5 s deadline covers the whole upload: files that take >5 s to send failed)
    r = requests.post(f"{rt.url}/transcribe", params={"ext": ext, "diarize": int(diarize), "req": req}, data=io.BytesIO(raw), headers={"Authorization": "Bearer " + rt.token}, timeout=(5, read_timeout))
    if r.status_code != 200: raise RuntimeError(f"runtime HTTP {r.status_code}: {r.text[:200]}")
    return r.json()

def transcribe_exec(rt, raw, ext, diarize=False, req="", read_timeout=900):
    sid = uuid.uuid4().hex[:8]
    ext = safe_ext(ext); req = "".join(c for c in req if c.isalnum())
    parts = [raw[i:i + CHUNK_RAW] for i in range(0, len(raw), CHUNK_RAW)] or [b""]
    def put(i):
        code = ("import base64,os\nos.makedirs('/content/in',exist_ok=True)\n"
                f"open('/content/in/{sid}.{i:05d}','wb').write(base64.b64decode('{base64.b64encode(parts[i]).decode()}'))\nprint('ok')")
        for attempt in range(3):
            try:
                out, _, _ = colab.run_py(rt.name, code)
                if "ok" in out: return
            except Exception as e:
                if attempt == 2: raise
            time.sleep(1)
        raise RuntimeError("chunk upload failed")
    futs = [UPLOAD_POOL.submit(put, i) for i in range(len(parts))]
    for f in futs: f.result()
    code = ("import glob,json,urllib.request\n"
            f"fs=sorted(glob.glob('/content/in/{sid}.*'))\nd=b''.join(open(f,'rb').read() for f in fs)\n"
            "import os\nfor f in fs: os.remove(f)\n"
            f"q=urllib.request.Request('http://127.0.0.1:{RT_PORT}/transcribe?ext={ext}&diarize={int(diarize)}&req={req}',data=d,method='POST',headers={{'Authorization':'Bearer {rt.token}'}})\n"
            f"print(json.dumps(json.loads(urllib.request.urlopen(q,timeout={int(read_timeout)}).read().decode())))")
    out, err, _ = colab.run_py(rt.name, code, timeout=read_timeout + 60)
    try: return json.loads(out.strip().splitlines()[-1])
    except Exception: raise RuntimeError("exec transcribe failed: " + (out + err)[-300:])

def do_transcribe(rt, raw, ext, diarize=False, req="", read_timeout=240):
    return transcribe_ts(rt, raw, ext, diarize, req, read_timeout) if rt.transport == "ts" else transcribe_exec(rt, raw, ext, diarize, req, read_timeout)

# ---------------- idle reaper & keepalive ----------------
async def reaper():
    while True:
        await asyncio.sleep(15)
        rt = STATE["rt"]
        if rt and STATE["inflight"] == 0 and not STATE["lock"].locked() and time.time() - STATE["last_used"] > IDLE_TIMEOUT:
            async with STATE["lock"]:
                if STATE["rt"] is rt and STATE["inflight"] == 0 and time.time() - STATE["last_used"] > IDLE_TIMEOUT:
                    await aio(drop_runtime, rt, f"idle > {IDLE_TIMEOUT:.0f}s")

async def keepalive_loop():
    while True:
        await asyncio.sleep(min(15.0, max(1.0, KEEPALIVE_S / 4)) if KEEPALIVE_S > 0 else 60.0)
        if KEEPALIVE_S <= 0:
            continue
        rt = STATE["rt"]
        if not rt or time.time() - rt.last_keepalive < KEEPALIVE_S:
            continue
        try:
            _, _, res = await aio(colab.run_py, rt.name, "print('ok')", 30, rt.ka_session)
            if isinstance(res, dict) and res.get("session") and not rt.ka_session:
                rt.ka_session = res["session"]
            rt.last_keepalive = time.time()
            log.info("runtime %s: keepalive ok (idle=%.0fs)", rt.name, time.time() - STATE["last_used"])
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("runtime %s: keepalive failed: %s", rt.name, str(e)[:200])
            if _is_not_found_err(e):
                async with STATE["lock"]:
                    if STATE["rt"] is rt:
                        await aio(drop_runtime, rt, "keepalive not found")
            else:
                rt.last_keepalive = time.time() - KEEPALIVE_S + min(60.0, KEEPALIVE_S)

def cleanup_orphans():
    try:
        for r in colab.list():
            log.warning("orphan runtime %s found at start; deleting", r.get("name"))
            colab.delete(r["name"])
    except Exception as e:
        log.error("orphan cleanup failed: %s", e)

# ---------------- HTTP API ----------------
app = FastAPI(title="stt-gateway")

@app.on_event("startup")
async def _startup():
    global JOB_SEM, RT_SEND
    # the runtime processes one request at a time: queue here, so a request's read timeout only covers its own
    # processing (a request waiting behind another one must not time out and drop a healthy runtime)
    STATE["lock"] = asyncio.Lock(); JOB_SEM = asyncio.Semaphore(1); RT_SEND = asyncio.Lock()
    load_jobs(); asyncio.create_task(job_janitor())
    adopted = None
    if ADOPT_RUNTIME:
        adopted = await aio(adopt_runtime)
        if adopted:
            STATE["rt"] = adopted
    if CLEANUP_ORPHANS:
        skip = {adopted.name} if adopted else set()
        # cleanup_orphans deletes every listed runtime; skip the one we just adopted
        if skip:
            try:
                for r in colab.list():
                    n = r.get("name")
                    if n and n not in skip:
                        log.warning("orphan runtime %s found at start; deleting", n)
                        colab.delete(n)
            except Exception as e:
                log.error("orphan cleanup failed: %s", e)
        else:
            await aio(cleanup_orphans)
    POOL.submit(fetch_triton_from_drive)
    asyncio.create_task(reaper())
    if KEEPALIVE_S > 0:
        asyncio.create_task(keepalive_loop())
    log.info("gateway started: bind=%s:%d accel=%s idle=%.0fs keepalive=%.0fs create_retry=%.0fs ts_key=%s", BIND, PORT, ACCEL, IDLE_TIMEOUT, KEEPALIVE_S, CREATE_RETRY_S, os.path.exists(TS_KEY_FILE))

@app.on_event("shutdown")
async def _shutdown():
    rt = STATE["rt"]
    if rt and KEEP_RUNTIME_ON_STOP:
        try:
            save_runtime_state(rt)
            log.info("runtime %s kept on shutdown (state saved)", rt.name)
        except Exception as e:
            log.error("save runtime state on shutdown failed: %s", type(e).__name__)
    elif rt:
        await aio(drop_runtime, rt, "gateway shutdown")
    if STATE.get("creating"):   # stopped in the middle of a cold start: do not leak the half-built runtime
        try: await aio(colab.delete, STATE["creating"]); log.info("runtime %s deleted (shutdown during setup)", STATE["creating"])
        except Exception as e: log.error("delete %s at shutdown failed: %s", STATE["creating"], e)

def check_auth(authorization: str):
    if not secrets.compare_digest(authorization or "", "Bearer " + API_KEY):
        raise HTTPException(401, "invalid api key")


def fetch_runtime_stats(rt, timeout=1.5):
    """Read-only proxy to runtime GET /stats. Returns None if missing, down, or not ts."""
    if not rt or getattr(rt, "transport", None) != "ts" or not getattr(rt, "url", None):
        return None
    try:
        r = requests.get(
            rt.url.rstrip("/") + "/stats",
            headers={"Authorization": "Bearer " + rt.token},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        if not isinstance(data, dict) or not data.get("ok"):
            return None
        out = {"ok": True}
        for k in ("vram_used_mb", "vram_total_mb", "gpu_util_pct", "temp_c", "power_w"):
            if data.get(k) is not None:
                out[k] = data[k]
        return out
    except Exception:
        return None

@app.get("/health")
async def health(authorization: str = Header("")):
    check_auth(authorization)
    rt = STATE["rt"]
    stats = await aio(fetch_runtime_stats, rt) if rt else None
    return {"ok": True, "runtime": None if not rt else {"name": rt.name, "transport": rt.transport, "age_s": round(time.time() - rt.created), "ready_s": rt.ready_s},
            "inflight": STATE["inflight"], "idle_s": round(time.time() - STATE["last_used"]), "idle_timeout_s": IDLE_TIMEOUT,
            "requests": STATE["requests"], "last_error": STATE["last_error"], "stats": stats}

@app.get("/runtime_stats")
async def runtime_stats(authorization: str = Header("")):
    check_auth(authorization)
    rt = STATE["rt"]
    stats = await aio(fetch_runtime_stats, rt) if rt else None
    return {"ok": True, "stats": stats}

@app.get("/v1/models")
async def models(authorization: str = Header("")):
    check_auth(authorization)
    return {"object": "list", "data": [{"id": m, "object": "model", "owned_by": "stt-gateway"} for m in ("haas-ja-v1.0", "whisper-1")]}

FORMATS = ("json", "text", "verbose_json", "diarized_json")

def safe_ext(ext):
    """file extension reduced to [A-Za-z0-9]{1,8}: it ends up in file names, URLs and (exec transport) generated code."""
    return "".join(c for c in (ext or "") if c.isascii() and c.isalnum())[:8].lower() or "wav"

def clean_segments(res, duration=None):
    """Auday validation: 0 <= start < end <= file duration, non-empty text, and the joined segment text is the whole transcript."""
    durs = [d for d in (res.get("duration"), duration) if isinstance(d, (int, float)) and d > 0]
    cap = math.floor(min(durs) * 1000) / 1000 if durs else None
    out = []
    for sg in res.get("segments") or []:
        try: st, en = float(sg["start"]), float(sg["end"])
        except (KeyError, TypeError, ValueError): continue
        txt = sg.get("text") or ""
        if not txt.strip(): continue
        st = max(st, 0.0)
        if cap is not None and en > st:   # clamp; text that starts past the end of the file becomes a short final segment
            en = min(en, cap); st = min(st, max(round(cap - 0.01, 3), 0.0))
        st, en = round(st, 3), round(en, 3)
        if not st < en: continue
        d = {"start": st, "end": en, "text": txt}
        if sg.get("speaker") not in (None, ""): d["speaker"] = sg["speaker"]
        out.append(d)
    if not out and (res.get("text") or "").strip() and cap:   # text without usable timing: one segment over the whole file
        out = [{"start": 0.0, "end": cap, "text": res["text"]}]
    return out, cap

# ---------------- hallucination post-filter ----------------
# Drops ASR fragments the model emits on noise/BGM. Switch: env STT_HALLU_FILTER (code default "1" = on; "0" = off).
HALLU_FILTER = env("STT_HALLU_FILTER", "1") == "1"
import re as _re
_HPUN = _re.compile(r'[、。！？!?,.\s「」…ー〜~]')
# Short fragments the ASR model tends to emit on noise/BGM. Small generic default; extend via STT_HALLU_LEX (comma-separated).
HALLU_LEX = {'拍手', '音楽'} | {w for w in env("STT_HALLU_LEX", "").split(",") if w}
def _hn(t): return len(_HPUN.sub('', t))
def filter_hallucinations(segs, duration, min_file_s=1.0, iso_gap=8.0, iso_dur=1.0, iso_chars=5, ctx_s=30.0):
    """-> (kept, dropped). R0 file < 1 s -> no text; R1 isolated short fragment (<1 s, <=5 chars, >=8 s silence both
    sides, no substantial segment (>=8 chars and >=1.5 s) within 30 s); R2 known hallucination word alone (<1.5 s,
    >=3 s gaps). R1/R2 never drop the only text-bearing segment of a file."""
    segs = [s for s in (segs or []) if (s.get("text") or "").strip()]
    try:
        for s in segs: float(s["start"]); float(s["end"])
    except (KeyError, TypeError, ValueError):
        return segs, []   # malformed timing: leave it to clean_segments
    if duration is not None and duration < min_file_s: return [], segs
    if len(segs) <= 1: return segs, []
    dur = duration if duration is not None else max(float(s["end"]) for s in segs)
    keep, drop = [], []
    big = [s for s in segs if _hn(s["text"]) >= 8 and float(s["end"]) - float(s["start"]) >= 1.5]
    for i, s in enumerate(segs):
        st, en = float(s["start"]), float(s["end"]); d = en - st; n = _hn(s["text"])
        gp = st - (float(segs[i-1]["end"]) if i else 0.0)
        gn = (float(segs[i+1]["start"]) if i + 1 < len(segs) else dur) - en
        near = any(b is not s and float(b["end"]) >= st - ctx_s and float(b["start"]) <= en + ctx_s for b in big)
        r1 = d < iso_dur and n <= iso_chars and gp >= iso_gap and gn >= iso_gap and not near
        r2 = _HPUN.sub('', s["text"]) in HALLU_LEX and d < 1.5 and gp >= 3 and gn >= 3
        (drop if (r1 or r2) else keep).append(s)
    return keep, drop

def make_body(res, fmt, language=None, duration=None):
    """Shape the runtime result for a response_format."""
    if fmt == "text": return res["text"]
    if fmt in ("verbose_json", "diarized_json"):
        if HALLU_FILTER:
            durs = [d for d in (res.get("duration"), duration) if isinstance(d, (int, float)) and d > 0]
            kept, dropped = filter_hallucinations(res.get("segments"), min(durs) if durs else None)
            if dropped:
                log.info("hallucination filter: dropped %d/%d segs: %s", len(dropped), len(dropped) + len(kept),
                         json.dumps([sg.get("text", "") for sg in dropped], ensure_ascii=False)[:1000])
                res = dict(res, segments=kept, text="".join(sg["text"] for sg in kept))
        segs, cap = clean_segments(res, duration)
        segs = [{"id": i, **sg} for i, sg in enumerate(segs)]
        text = "".join(sg["text"] for sg in segs)
        n_in = len(res.get("segments") or [])
        if n_in != len(segs) or text != res.get("text", ""):
            log.warning("response fixed: segs %d->%d text_len %d->%d cap=%s", n_in, len(segs), len(res.get("text", "")), len(text), cap)
        dur = duration if duration is not None else res.get("duration")
        return {"task": "transcribe", "language": language or "ja", "duration": dur, "text": text, "segments": segs}
    return {"text": res["text"]}

async def run_transcription(raw, ext, diarize, name, req="", attempts=2, read_timeout=240):
    """Get a runtime, transcribe, retry once on a fresh runtime. Returns the runtime's result dict."""
    t0 = time.time(); res = None
    for attempt in range(1, attempts + 1):
        async with RT_SEND:
            rt = await get_runtime()
            cold = time.time() - t0 > 5
            try:
                res = await aio(do_transcribe, rt, raw, ext, diarize, req, read_timeout)
                break
            except Exception as e:
                STATE["last_error"] = f"{time.strftime('%F %T')} {e}"[:300]
                log.error("transcribe failed (attempt %d, transport %s): %s", attempt, rt.transport, e)
                if attempt == attempts: raise HTTPException(502, "transcription failed: " + str(e)[:200])
                async with STATE["lock"]:
                    if STATE["rt"] is rt: await aio(drop_runtime, rt, "failed request")
    log.info("transcribed %s bytes=%d dur=%.1fs asr=%.2fs diar=%s/%.2fs spk=%s segs=%d total=%.1fs transport=%s cold=%s", name, len(raw), res.get("duration", 0),
             res.get("asr_elapsed", res.get("elapsed", 0)), res.get("diarized"), res.get("diar_elapsed", 0), res.get("n_speakers"), len(res.get("segments") or []),
             time.time() - t0, rt.transport, cold)
    if res.get("diar_error"): log.warning("diarization failed, returned without speakers: %s", res["diar_error"])
    return res

@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request, file: UploadFile = File(...), model: str = Form("haas-ja-v1.0"), response_format: str = Form("json"),
                         language: str = Form(None), prompt: str = Form(None), temperature: float = Form(0.0),
                         authorization: str = Header(""), x_auday_async: str = Header("")):
    check_auth(authorization)
    if response_format not in FORMATS:
        raise HTTPException(400, "response_format must be json, text, verbose_json or diarized_json")
    raw = await file.read()
    if not raw: raise HTTPException(400, "empty file")
    if len(raw) > MAX_BYTES: raise HTTPException(413, "file too large")
    ext = safe_ext(os.path.splitext(file.filename or "")[1].lstrip("."))
    if x_auday_async.strip() == "1":
        return await create_job(raw, ext, file.filename, response_format, language)
    diarize = DIARIZE and response_format in ("verbose_json", "diarized_json")
    STATE["inflight"] += 1; STATE["requests"] += 1
    try:
        res = await run_transcription(raw, ext, diarize, file.filename)
    finally:
        STATE["inflight"] -= 1; STATE["last_used"] = time.time()
    try: hdr_dur = audio_duration(raw)   # clamp to the container duration Auday measures, too
    except Exception: hdr_dur = None
    body = make_body(res, response_format, language, hdr_dur)
    if response_format != "text":
        enqueue_auday_json(obj=body, filename=file.filename, job_id=None)
    return PlainTextResponse(body) if response_format == "text" else body

# ---------------- Auday async jobs ----------------
import hashlib, re, shutil, struct
JOBS = {}            # task_id -> meta dict (persisted as jobs/<id>/meta.json)
JOB_WAIT = {}        # task_id -> list of asyncio.Event woken on change
JOB_TASKS = set()
JOB_SEM = None
RT_SEND = None
HEX64 = re.compile(r"^[0-9a-f]{64}$")

def audio_duration(raw):
    """Duration in seconds from container headers (no decoder needed). Raises ValueError if unknown."""
    b = raw
    if b[:4] in (b"RIFF", b"RF64") and b[8:12] == b"WAVE":
        pos, fmt = 12, None
        while pos + 8 <= len(b):
            cid, sz = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
            if cid == b"fmt ":
                tag, ch, sr, brate, align, bits = struct.unpack("<HHIIHH", b[pos + 8:pos + 24]); fmt = (ch, sr, brate, align)
            elif cid == b"data":
                if fmt is None: raise ValueError("wav: data before fmt")
                avail = len(b) - (pos + 8)
                n = avail if sz in (0, 0xFFFFFFFF) or sz > avail else sz
                brate = fmt[2] or fmt[1] * fmt[3]   # byte rate, or sample rate x block align if the header field is 0
                if not brate: raise ValueError("wav: invalid fmt header")
                return n / brate
            pos += 8 + sz + (sz & 1)
        raise ValueError("wav: no data chunk")
    if b[:4] == b"fLaC":
        v = int.from_bytes(b[18:26], "big"); sr = v >> 44; total = v & ((1 << 36) - 1)
        if sr and total: return total / sr
    if b[4:8] == b"ftyp" or b"moov" in b[:65536] or b"moov" in b[-4_000_000:]:
        def find(buf, path, start=0, end=None):
            end = len(buf) if end is None else end; pos = start
            while pos + 8 <= end:
                sz, typ = struct.unpack(">I4s", buf[pos:pos + 8]); hdr = 8
                if sz == 1: sz = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]; hdr = 16
                elif sz == 0: sz = end - pos
                if typ == path[0]:
                    return (pos + hdr, pos + sz) if len(path) == 1 else find(buf, path[1:], pos + hdr, pos + sz)
                pos += sz if sz else 8
            return None
        r = find(b, [b"moov", b"mvhd"])
        if r:
            p = r[0]; ver = b[p]
            if ver == 1: ts, du = struct.unpack(">IQ", b[p + 20:p + 32])
            else: ts, du = struct.unpack(">II", b[p + 12:p + 20])
            if ts and du: return du / ts
    # mp3 (Layer III only)
    p = 0
    if b[:3] == b"ID3": p = 10 + ((b[6] << 21) | (b[7] << 14) | (b[8] << 7) | b[9])
    lim = min(len(b) - 8, p + 65536)
    while p < lim:
        if b[p] == 0xFF and (b[p + 1] & 0xE0) == 0xE0 and ((b[p + 1] >> 1) & 3) == 1 and ((b[p + 1] >> 3) & 3) != 1:
            ver = (b[p + 1] >> 3) & 3; bi = b[p + 2] >> 4; si = (b[p + 2] >> 2) & 3
            if bi in (0, 15) or si == 3: p += 1; continue
            v1 = ver == 3
            sr = {3: [44100, 48000, 32000], 2: [22050, 24000, 16000], 0: [11025, 12000, 8000]}[ver][si]
            br = ([0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320] if v1 else
                  [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160])[bi] * 1000
            spf = 1152 if v1 else 576; mono = (b[p + 3] >> 6) == 3
            xo = p + 4 + ((17 if mono else 32) if v1 else (9 if mono else 17))
            if b[xo:xo + 4] in (b"Xing", b"Info") and b[xo + 7] & 1:
                return struct.unpack(">I", b[xo + 8:xo + 12])[0] * spf / sr
            return (len(b) - p) * 8 / br
        p += 1
    raise ValueError("unsupported audio format (need wav, m4a/mp4, flac or mp3 for async jobs)")

def job_dir(tid): return os.path.join(JOBS_DIR, tid)

def job_save(meta):
    d = job_dir(meta["task_id"]); os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, "meta.json.tmp")
    with open(tmp, "w") as f: json.dump(meta, f)
    os.replace(tmp, os.path.join(d, "meta.json"))

def job_notify(tid):
    for ev in JOB_WAIT.pop(tid, []): ev.set()

def public_status(meta):
    st = {"state": meta["state"], "processed_seconds": min(round(meta["duration_seconds"] if meta["state"] == "completed" else meta.get("processed_seconds", 0.0), 3), meta["duration_seconds"]),
          "duration_seconds": meta["duration_seconds"]}
    if meta["state"] == "failed": st["error"] = str(meta.get("error", ""))[:200]
    return st

async def create_job(raw, ext, filename, response_format, language):
    try: dur = audio_duration(raw)
    except Exception as e: raise HTTPException(400, f"cannot read audio duration: {e}")
    tid, token = secrets.token_hex(32), secrets.token_hex(32)
    d = job_dir(tid); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "audio." + ext), "wb") as f: f.write(raw)
    meta = {"task_id": tid, "token_sha256": hashlib.sha256(token.encode()).hexdigest(), "state": "queued", "processed_seconds": 0.0,
            "duration_seconds": round(dur, 3), "created": time.time(), "ext": ext, "filename": filename,
            "format": "diarized_json" if response_format == "diarized_json" else "verbose_json", "language": language}
    JOBS[tid] = meta; job_save(meta)
    STATE["inflight"] += 1; STATE["requests"] += 1
    spawn_job(tid)
    log.info("job %s queued: %s bytes=%d dur=%.2fs", tid[:8], filename, len(raw), dur)
    return JSONResponse({"auday_async": 1, "task_id": tid, "result_token": token, "duration_seconds": round(dur, 3)}, status_code=202)

def spawn_job(tid):
    t = asyncio.create_task(run_job(tid)); JOB_TASKS.add(t); t.add_done_callback(JOB_TASKS.discard)

async def progress_poller(tid, stop):
    while not stop.is_set():
        await asyncio.sleep(2)
        rt = STATE["rt"]
        if rt is None or rt.transport != "ts" or rt.url is None: continue
        try:
            r = await aio(lambda: requests.get(f"{rt.url}/progress/{tid}", headers={"Authorization": "Bearer " + rt.token}, timeout=3).json())
            p = float(r.get("processed_seconds", 0.0)); m = JOBS[tid]
            if p > m.get("processed_seconds", 0.0) and m["state"] == "processing":
                m["processed_seconds"] = min(p, m["duration_seconds"]); job_notify(tid)
        except Exception: pass

async def run_job(tid):
    meta = JOBS[tid]
    try:
        async with JOB_SEM:
            meta["state"] = "processing"; job_save(meta); job_notify(tid)
            d = job_dir(tid); af = os.path.join(d, "audio." + meta["ext"])
            raw = open(af, "rb").read()
            stop = asyncio.Event(); poll = asyncio.create_task(progress_poller(tid, stop))
            try:
                res = await run_transcription(raw, meta["ext"], DIARIZE, meta.get("filename") or tid[:8], req=tid, attempts=3, read_timeout=1800)
            finally:
                stop.set(); poll.cancel()
            body = make_body(res, meta["format"], meta.get("language"), meta["duration_seconds"])
            with open(os.path.join(d, "result.json.tmp"), "w") as f: json.dump(body, f, ensure_ascii=False)
            os.replace(os.path.join(d, "result.json.tmp"), os.path.join(d, "result.json"))
            try:
                raw_json = open(os.path.join(d, "result.json"), "rb").read()
                enqueue_auday_json(raw_bytes=raw_json, filename=meta.get("filename"), job_id=tid)
            except Exception:
                log.error("outbox write failed: %s", "job")
            meta["state"] = "completed"; meta["processed_seconds"] = meta["duration_seconds"]
            try: os.remove(af)
            except OSError: pass
            log.info("job %s completed", tid[:8])
    except BaseException as e:
        if isinstance(e, asyncio.CancelledError): raise   # gateway stopping: stays 'processing' on disk and is re-queued at next start
        meta["state"] = "failed"; meta["error"] = (e.detail if isinstance(e, HTTPException) else f"{type(e).__name__}: {e}")
        log.error("job %s failed: %s", tid[:8], meta["error"])
        try: os.remove(os.path.join(job_dir(tid), "audio." + meta["ext"]))   # private recording: failed jobs are not retried, so do not keep it
        except OSError: pass
    finally:
        STATE["inflight"] -= 1; STATE["last_used"] = time.time()
        job_save(meta); job_notify(tid)

def load_jobs():
    os.makedirs(JOBS_DIR, exist_ok=True); n = 0
    for tid in os.listdir(JOBS_DIR):
        try:
            meta = json.load(open(os.path.join(job_dir(tid), "meta.json")))
        except Exception: continue
        if time.time() - meta.get("created", 0) > JOB_RETENTION_S:
            shutil.rmtree(job_dir(tid), ignore_errors=True); continue
        JOBS[tid] = meta
        if meta["state"] in ("queued", "processing"):
            if any(f.startswith("audio.") for f in os.listdir(job_dir(tid))):
                meta["state"] = "queued"; meta["processed_seconds"] = 0.0; STATE["inflight"] += 1; n += 1; spawn_job(tid)
            else:
                meta["state"] = "failed"; meta["error"] = "audio lost on restart"; job_save(meta)
    log.info("jobs loaded: %d total, %d re-queued", len(JOBS), n)

async def job_janitor():
    while True:
        await asyncio.sleep(3600)
        for tid, m in list(JOBS.items()):
            if time.time() - m.get("created", 0) > JOB_RETENTION_S and m["state"] in ("completed", "failed"):
                JOBS.pop(tid, None); shutil.rmtree(job_dir(tid), ignore_errors=True); log.info("job %s expired", tid[:8])

async def job_status(tid: str, request: Request):
    if not HEX64.match(tid) or tid not in JOBS: raise HTTPException(404, "unknown job")
    try: wait = float((await request.json()).get("wait_seconds", 0) or 0)
    except Exception: wait = 0.0
    wait = max(0.0, min(wait, 55.0)); meta = JOBS[tid]
    if wait and meta["state"] in ("queued", "processing"):
        s0 = (meta["state"], meta.get("processed_seconds", 0.0))
        deadline = time.time() + wait
        while time.time() < deadline and meta["state"] in ("queued", "processing") and (meta["state"], meta.get("processed_seconds", 0.0)) == s0:
            ev = asyncio.Event(); JOB_WAIT.setdefault(tid, []).append(ev)
            try: await asyncio.wait_for(ev.wait(), timeout=max(0.05, deadline - time.time()))
            except asyncio.TimeoutError: break
    return JSONResponse(public_status(meta))

async def job_result(tid: str, authorization: str = Header(""), x_auday_result_token: str = Header("")):
    check_auth(authorization)
    if not HEX64.match(tid) or tid not in JOBS: raise HTTPException(404, "unknown job")
    meta = JOBS[tid]
    if not secrets.compare_digest(hashlib.sha256((x_auday_result_token or "").encode()).hexdigest(), meta["token_sha256"]):
        raise HTTPException(403, "invalid result token")
    if meta["state"] == "failed": return JSONResponse({"state": "failed", "error": str(meta.get("error", ""))[:200]}, status_code=500)
    if meta["state"] != "completed": return JSONResponse(public_status(meta), status_code=202)
    return Response(open(os.path.join(job_dir(tid), "result.json"), "rb").read(), media_type="application/json")

# the endpoint base the app is configured with may be the transcription URL, /v1, or the host root: serve all three
for _p in ("/v1/audio/transcriptions/jobs", "/v1/jobs", "/jobs"):
    app.add_api_route(_p + "/{tid}/status", job_status, methods=["POST"])
    app.add_api_route(_p + "/{tid}/result", job_result, methods=["GET"])


async def main():
    socks = []
    for host in BIND:
        for _ in range(60):   # tailscale IP may not exist yet at boot
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, PORT)); s.listen(128); s.setblocking(False); socks.append(s); break
            except OSError as e:
                s.close(); log.warning("bind %s:%d failed: %s; retrying", host, PORT, e); await asyncio.sleep(2)
        else:
            log.error("could not bind %s", host)
    if not socks: sys.exit(1)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    await server.serve(sockets=socks)

if __name__ == "__main__":
    asyncio.run(main())
