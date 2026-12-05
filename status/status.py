#!/usr/bin/env python3
"""Read-only live status page for stt-gateway. Does not modify or restart the gateway.

Also offers a pre-warm button: POST a 0.5s silent wav to the existing
transcription endpoint (rate-limited; ignored while a runtime exists or is being created).
"""
from __future__ import annotations

import io, json, os, re, struct, subprocess, threading, time, traceback
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

JST = timezone(timedelta(hours=9), name="JST")
HOME_GW = Path(os.environ.get("STT_GATEWAY_HOME", str(Path.home() / "stt-gateway")))
JOBS_DIR = HOME_GW / "jobs"
LOG_FILE = HOME_GW / "logs" / "gateway.log"
API_KEY_FILE = HOME_GW / "api_key"
# Dedicated Colab CLI OAuth copy for CU reads. Never read or write the gateway's colab_oauth.json.
CLI_OAUTH_FILE = Path(os.environ.get(
    "STT_STATUS_COLAB_OAUTH",
    str(Path.home() / "stt-status" / "colab_cli_oauth.json"),
))
CCU_INFO_URL = "https://colab.research.google.com/tun/m/ccu-info"
CU_CACHE_S = 300.0
CU_CACHE_FAIL_S = 60.0
GW_BASE = os.environ.get("STT_STATUS_GW", "http://127.0.0.1:8090")
BIND = os.environ.get("STT_STATUS_BIND", "127.0.0.1")
PORT = int(os.environ.get("STT_STATUS_PORT", "8001"))
STARTED = time.time()
WARM_COOLDOWN_S = 60.0

_lock = threading.Lock()
_warm = {"last_at": 0.0, "busy": False, "last_result": None}
_cu_cache = {"t": 0.0, "data": None}

# ---------------- helpers ----------------
def now_jst() -> datetime:
    return datetime.now(JST)

def fmt_jst(ts: float | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, JST).strftime("%Y-%m-%d %H:%M:%S")

def fmt_hm(ts: float | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, JST).strftime("%H:%M:%S")

def parse_log_ts(s: str) -> float | None:
    """Parse gateway.log (naive, VM is UTC) or journalctl ISO timestamps."""
    s = s.strip()
    for fmt, tz in (
        ("%Y-%m-%d %H:%M:%S", timezone.utc),
        ("%Y-%m-%dT%H:%M:%S%z", None),
    ):
        try:
            # journal: 2026-11-29T14:32:49+00:00 — already has offset if %z
            if "%z" in fmt:
                # support +00:00
                ss = s.replace("Z", "+0000")
                if len(ss) >= 6 and (ss[-3] == ":"):
                    ss = ss[:-3] + ss[-2:]
                dt = datetime.strptime(ss[:len("2026-11-29T14:32:49+0000")], "%Y-%m-%dT%H:%M:%S%z")
                return dt.timestamp()
            dt = datetime.strptime(s[:19], fmt)
            return dt.replace(tzinfo=timezone.utc).timestamp()
        except Exception:
            continue
    return None

def api_key() -> str:
    return os.environ.get("STT_API_KEY", "") or API_KEY_FILE.read_text().strip()

def gw_get(path: str, timeout: float = 8):
    req = Request(GW_BASE + path, headers={"Authorization": "Bearer " + api_key()})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def silent_wav(seconds: float = 0.5, sr: int = 16000) -> bytes:
    n = int(sr * seconds)
    data = b"\x00\x00" * n
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(data)))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(data)))
    buf.write(data)
    return buf.getvalue()

def sanitize_error(err: str | None) -> str | None:
    if not err:
        return None
    s = str(err)
    if "Precondition" in s:
        return "Precondition check failed"
    if "runtime setup failed recently" in s:
        return "ランタイム確保が直前に失敗（再試行待ち）"
    if "runtime setup failed" in s:
        return "ランタイム確保に失敗"
    if "HTTP 500" in s:
        return "ランタイム HTTP 500"
    if "HTTP 502" in s or "HTTP 503" in s:
        m = re.search(r"HTTP 50[0-9]", s)
        return "ランタイム " + (m.group(0) if m else "HTTP エラー")
    if re.search(r"\b(timeout|Timeout|timed out)\b", s):
        return "タイムアウト"
    # unknown: do not leak possible content
    return "失敗"

def strip_file_tokens(line: str) -> str:
    line = re.sub(r"queued: \S+", "queued: <file>", line)
    line = re.sub(r"transcribed \S+", "transcribed <file>", line)
    line = re.sub(r"(text|transcript|content|prompt|audio_preview)\s*[:=].*$", r"\1=<redacted>", line, flags=re.I)
    return line

# ---------------- data collectors ----------------
def gateway_unit_info() -> dict:
    out = {"active": None, "since": None, "since_jst": None, "uptime_s": None, "pid": None}
    try:
        raw = subprocess.check_output(
            ["systemctl", "show", "stt-gateway", "-p", "ActiveState,ActiveEnterTimestamp,MainPID", "--no-pager"],
            text=True, timeout=5,
        )
        d = dict(l.split("=", 1) for l in raw.splitlines() if "=" in l)
        out["active"] = d.get("ActiveState")
        out["pid"] = int(d["MainPID"]) if d.get("MainPID", "0") not in ("", "0") else None
        ts = d.get("ActiveEnterTimestamp") or ""
        # e.g. Sun 2026-11-29 14:13:12 UTC
        try:
            dt = datetime.strptime(ts, "%a %Y-%m-%d %H:%M:%S %Z").replace(tzinfo=timezone.utc)
            out["since"] = dt.timestamp()
            out["since_jst"] = fmt_jst(out["since"])
            out["uptime_s"] = int(time.time() - out["since"])
        except Exception:
            out["since_raw"] = ts
    except Exception:
        pass
    return out

def collect_jobs(limit: int = 20) -> dict:
    queued = 0
    processing = 0
    recent = []
    if not JOBS_DIR.is_dir():
        return {"queued": 0, "processing": 0, "recent": []}
    cands = []
    for p in JOBS_DIR.glob("*/meta.json"):
        try:
            st = p.stat()
        except OSError:
            continue
        cands.append((st.st_mtime, p))
    cands.sort(reverse=True)
    # count live from a wider recent window (mtime 2 days is plenty; also scan first 400 newest for counts)
    scan = cands[:800]
    metas = []
    for _, p in scan:
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        stt = d.get("state")
        if stt in ("queued", "pending"):
            queued += 1
        elif stt in ("processing", "running", "in_progress"):
            processing += 1
        created = d.get("created") or 0
        metas.append((created, d, p.parent.name))
    metas.sort(key=lambda x: x[0], reverse=True)
    for created, d, dirname in metas[:limit]:
        tid = (d.get("task_id") or dirname)[:8]
        rec = {
            "id": tid,
            "time_jst": fmt_jst(created) if created else None,
            "ts": created or None,
            "duration_s": d.get("duration_seconds"),
            "processed_s": d.get("processed_seconds"),
            "state": d.get("state"),
            "error": sanitize_error(d.get("error")) if d.get("state") == "failed" else None,
        }
        model = d.get("asr_model") or d.get("model")
        if model and str(model).strip() and str(model).strip() != "—":
            rec["model"] = str(model).strip()
        recent.append(rec)
    return {"queued": queued, "processing": processing, "recent": recent}

_LOG_KEEP = re.compile(
    r"(runtime setup attempt|runtime setup failed|runtime created:|runtime \S+: ready|runtime \S+ deleted|"
    r"job \S+ (queued|completed|failed)|Precondition|create_runtime|keepalive|transcribe failed)",
    re.I,
)
_LOG_DROP = re.compile(r"(hallucin|transcript|segment text|dropped fragment|asr text)", re.I)

def _iter_log_lines():
    # Prefer gateway.log (same process output). Fall back to journalctl.
    lines = []
    if LOG_FILE.is_file():
        try:
            # last ~4000 lines without loading the whole file if huge
            data = LOG_FILE.read_bytes()
            if len(data) > 1_500_000:
                data = data[-1_500_000:]
            text = data.decode("utf-8", "replace")
            lines = text.splitlines()[-4000:]
        except Exception:
            lines = []
    if not lines:
        try:
            raw = subprocess.check_output(
                ["journalctl", "-u", "stt-gateway", "--since", "4 hours ago", "--no-pager", "-o", "short-iso"],
                text=True, timeout=8, stderr=subprocess.DEVNULL,
            )
            lines = raw.splitlines()
        except Exception:
            lines = []
    for line in lines:
        if _LOG_DROP.search(line):
            continue
        if not _LOG_KEEP.search(line):
            continue
        yield strip_file_tokens(line)

def parse_runtime_events() -> dict:
    events = []  # sanitized for the page
    last_precond_ts = None
    last_attempt = None
    last_attempt_ts = None
    last_created = None
    last_created_ts = None
    last_ready_ts = None
    last_deleted_ts = None
    last_setup_fail_ts = None
    creating_cycle_start = None
    for line in _iter_log_lines():
        # timestamp at start of gateway.log: 2026-11-29 14:32:49,000
        mts = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", line)
        if not mts:
            mts = re.search(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2}|Z)?)", line)
        ts = parse_log_ts(mts.group(1)) if mts else None
        msg = line[mts.end(1):].lstrip(" ,") if mts else line
        # drop logger prefix "INFO " etc
        msg = re.sub(r"^\d{4}-\d{2}-\d{2}T\S+\s+\S+\s+\S+\[\d+\]:\s+", "", msg)
        msg = re.sub(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+\s+", "", msg)

        ev = None
        m = re.search(r"runtime setup attempt (\d+) failed.*?retry in ([\d.]+)s, ([\d.]+)s left", msg)
        if m:
            last_attempt = int(m.group(1))
            last_attempt_ts = ts
            if "Precondition" in msg:
                last_precond_ts = ts
            ev = {"kind": "attempt", "n": last_attempt, "retry_in_s": float(m.group(2)), "left_s": float(m.group(3)),
                  "precondition": "Precondition" in msg}
        elif "Precondition" in msg:
            last_precond_ts = ts
            ev = {"kind": "precondition"}
        m = re.search(r"runtime created: (runtimes/\S+)", msg)
        if m:
            last_created = m.group(1)
            last_created_ts = ts
            ev = {"kind": "created", "name": last_created}
        m = re.search(r"runtime (runtimes/\S+): ready in ([\d.]+)s", msg)
        if m:
            last_ready_ts = ts
            ev = {"kind": "ready", "name": m.group(1), "ready_s": float(m.group(2))}
        m = re.search(r"runtime (runtimes/\S+) deleted \(([^)]*)\)", msg)
        if m:
            last_deleted_ts = ts
            ev = {"kind": "deleted", "name": m.group(1), "why": m.group(2)[:80]}
        m = re.search(r"runtime setup failed after (\d+) attempts", msg)
        if m:
            last_setup_fail_ts = ts
            last_attempt = int(m.group(1))
            ev = {"kind": "setup_failed", "n": last_attempt}
        m = re.search(r"job ([0-9a-f]{8}) queued:", msg)
        if m:
            ev = ev or {"kind": "queued", "id": m.group(1)}
        m = re.search(r"job ([0-9a-f]{8}) completed", msg)
        if m:
            ev = ev or {"kind": "completed", "id": m.group(1)}
        m = re.search(r"job ([0-9a-f]{8}) failed:", msg)
        if m:
            ev = ev or {"kind": "job_failed", "id": m.group(1), "error": sanitize_error(msg)}

        if ev and ts:
            ev["ts"] = ts
            ev["time_jst"] = fmt_hm(ts)
            events.append(ev)

    return {
        "events": events[-18:],
        "last_precond_ts": last_precond_ts,
        "last_precond_jst": fmt_jst(last_precond_ts),
        "last_attempt": last_attempt,
        "last_attempt_ts": last_attempt_ts,
        "last_attempt_jst": fmt_jst(last_attempt_ts),
        "last_created": last_created,
        "last_created_ts": last_created_ts,
        "last_ready_ts": last_ready_ts,
        "last_deleted_ts": last_deleted_ts,
        "last_setup_fail_ts": last_setup_fail_ts,
    }

def runtime_phase(health: dict | None, ev: dict) -> dict:
    """Classify: running / setting_up / acquiring / none."""
    rt = (health or {}).get("runtime")
    inflight = (health or {}).get("inflight") or 0
    now = time.time()
    if rt:
        return {"code": "running", "label": "稼働中", "name": rt.get("name"), "transport": rt.get("transport"),
                "age_s": rt.get("age_s"), "ready_s": rt.get("ready_s")}
    created_ts, ready_ts, deleted_ts, fail_ts, att_ts = (
        ev.get("last_created_ts") or 0, ev.get("last_ready_ts") or 0,
        ev.get("last_deleted_ts") or 0, ev.get("last_setup_fail_ts") or 0,
        ev.get("last_attempt_ts") or 0,
    )
    # setup started if created more recently than ready/deleted/fail
    if created_ts and created_ts >= max(ready_ts, deleted_ts, fail_ts) and (now - created_ts) < 600:
        return {"code": "setting_up", "label": "セットアップ中", "name": ev.get("last_created"),
                "for_s": int(now - created_ts)}
    # acquiring if recent attempts and not finished failing this cycle, or inflight with no runtime
    recent_try = max(att_ts, created_ts)
    if inflight > 0 and (not fail_ts or fail_ts < recent_try or (now - fail_ts) < 20):
        return {"code": "acquiring", "label": "確保中", "attempt": ev.get("last_attempt"),
                "for_s": int(now - att_ts) if att_ts else None}
    if att_ts and (now - att_ts) < 360 and (not fail_ts or fail_ts < att_ts or (now - fail_ts) < 20):
        return {"code": "acquiring", "label": "確保中", "attempt": ev.get("last_attempt"),
                "for_s": int(now - att_ts)}
    return {"code": "none", "label": "ランタイムなし"}

def idle_countdown(health: dict | None, phase: dict) -> dict:
    if not health or phase.get("code") != "running":
        return {"state": "stopped", "label": "停止済み", "remain_s": None, "idle_s": None, "timeout_s": 600}
    timeout = float(health.get("idle_timeout_s") or 600)
    idle = float(health.get("idle_s") or 0)
    inflight = int(health.get("inflight") or 0)
    if inflight > 0:
        return {"state": "paused", "label": "処理中（完了後にカウント開始）",
                "remain_s": int(timeout), "idle_s": int(idle), "timeout_s": int(timeout), "inflight": inflight}
    remain = max(0, int(timeout - idle))
    return {"state": "counting", "label": "稼働中", "remain_s": remain, "idle_s": int(idle),
            "timeout_s": int(timeout), "deadline_jst": fmt_jst(time.time() + remain)}

def _save_cli_oauth(creds) -> None:
    """Atomically write refreshed credentials. Mode 600. Never logs contents."""
    path = CLI_OAUTH_FILE
    tmp = path.with_suffix(".json.tmp")
    payload = creds.to_json()
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass

def _cli_credentials():
    from google.oauth2.credentials import Credentials
    import google.auth.transport.requests as gr
    if not CLI_OAUTH_FILE.is_file():
        raise FileNotFoundError("cli oauth missing")
    info = json.loads(CLI_OAUTH_FILE.read_text())
    c = Credentials.from_authorized_user_info(info)
    if not c.valid:
        if not c.refresh_token:
            raise RuntimeError("cli oauth has no refresh token")
        c.refresh(gr.Request())
        _save_cli_oauth(c)
    return c

def colab_snapshot() -> dict:
    """CU balance/rate via Colab CLI OAuth and GET /tun/m/ccu-info. Does not touch gateway OAuth."""
    now = time.time()
    with _lock:
        cached = _cu_cache["data"]
        age = now - _cu_cache["t"] if cached else 1e9
        ttl = CU_CACHE_S if (cached and cached.get("ok")) else CU_CACHE_FAIL_S
        if cached and age < ttl:
            return cached
    data = {
        "balance": None,
        "rate_hourly": None,
        "assignments": None,
        "fetched_jst": None,
        "ok": False,
        "balance_note": None,
    }
    try:
        import requests as rq
        c = _cli_credentials()
        r = rq.get(
            CCU_INFO_URL,
            headers={
                "Authorization": "Bearer " + c.token,
                "Accept": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
            },
            params={"authuser": "0"},
            timeout=20,
        )
        body = r.text or ""
        if body.startswith(")]}'"):
            body = body.split("\n", 1)[-1]
        if not r.ok:
            raise RuntimeError("ccu-info HTTP %s" % r.status_code)
        info = json.loads(body)
        bal = info.get("currentBalance")
        rate = info.get("consumptionRateHourly")
        asg = info.get("assignmentsCount")
        data["balance"] = None if bal is None else round(float(bal), 2)
        data["rate_hourly"] = None if rate is None else round(float(rate), 2)
        data["assignments"] = None if asg is None else int(asg)
        data["fetched_jst"] = fmt_jst(time.time())
        data["ok"] = True
    except Exception as e:
        data["error"] = type(e).__name__
        data["balance_note"] = "残量を取得できませんでした"
    with _lock:
        _cu_cache["t"] = time.time()
        _cu_cache["data"] = data
    return data

def _fmt_bytes(n: int) -> str:
    if n < 1024:
        return "%d B" % n
    kb = n / 1024
    if kb < 10:
        return "%.1f KB" % kb
    if kb < 1024:
        return "%d KB" % round(kb)
    mb = n / (1024 * 1024)
    return "%.1f MB" % mb if mb < 10 else "%d MB" % round(mb)

def _job_id_from_outbox_name(name: str) -> str | None:
    stem = name[:-5] if name.endswith(".json") else name
    if "-" not in stem:
        return None
    jid = stem.rsplit("-", 1)[-1]
    if jid.isalnum() and 8 <= len(jid) <= 64:
        return jid[:8]
    return None

def _sent_size(name: str, last_ok_jst: str | None, sent: Path) -> int | None:
    if not name or not sent.is_dir():
        return None
    cands = []
    if last_ok_jst and len(last_ok_jst) >= 10 and last_ok_jst[4] == "-" and last_ok_jst[7] == "-":
        y, m, d = last_ok_jst[:10].split("-")
        cands.append(sent / y / m / d / name)
    for p in cands:
        try:
            if p.is_file() and p.name == name:
                return p.stat().st_size
        except OSError:
            pass
    try:
        for p in sent.rglob(name):
            try:
                if p.is_file() and p.name == name:
                    return p.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    return None

def drive_upload_status() -> dict:
    path = Path(os.environ.get("STT_DRIVE_STATUS", str(HOME_GW / "outbox-status.json")))
    outbox = Path(os.environ.get("STT_OUTBOX", str(HOME_GW / "outbox")))
    sent = Path(os.environ.get("STT_OUTBOX_SENT", str(HOME_GW / "sent")))
    pending = 0
    if outbox.is_dir():
        pending = len([x for x in outbox.iterdir() if x.is_file() and x.suffix == ".json" and not x.name.endswith(".tmp")])
    # Do not expose last_file / original names to the page.
    data = {"pending": pending, "last_ok_jst": None, "last_error": None, "account": None, "root_url": None, "ok": None,
            "last_job_id": None, "last_bytes": None, "last_size": None}
    try:
        if path.is_file():
            raw = json.loads(path.read_text())
            for k in ("last_ok_jst", "last_error", "last_error_jst", "account", "root_url", "ok"):
                if k in raw:
                    data[k] = raw[k]
            if raw.get("pending") is not None and pending == 0:
                data["pending"] = int(raw.get("pending") or 0) if not outbox.is_dir() else pending
            last_name = raw.get("last_file")
            if isinstance(last_name, str) and last_name:
                data["last_job_id"] = _job_id_from_outbox_name(last_name)
                nbytes = _sent_size(last_name, data.get("last_ok_jst"), sent)
                if nbytes is not None:
                    data["last_bytes"] = nbytes
                    data["last_size"] = _fmt_bytes(nbytes)
    except Exception:
        data["ok"] = False
    return data


def _configured_asr_model() -> str | None:
    try:
        text = (HOME_GW / "runtime_server.py").read_text(errors="replace")
    except Exception:
        return None
    m = re.search(r"load_model\(\s*[\'\"]([^\'\"]+)[\'\"]", text)
    return m.group(1) if m else None

def _configured_accel() -> str:
    # Read-only: STT_ACCEL is not on the unit, gateway default is L4.
    return os.environ.get("STT_ACCEL", "L4")

def runtime_detail(health: dict | None, phase: dict) -> dict:
    """Fields available without changing the gateway or runtime_server."""
    rt = ((health or {}).get("runtime") or {}) if health else {}
    present = phase.get("code") == "running" and bool(rt)
    name = (rt.get("name") or phase.get("name") or "") if present else ""
    short = name.replace("runtimes/", "").strip() or None
    age = rt.get("age_s")
    ready = rt.get("ready_s")
    uptime_s = None
    if present and age is not None:
        try:
            uptime_s = max(0, int(age) - int(round(float(ready or 0))))
        except Exception:
            uptime_s = int(age)
    data = {
        "present": present,
        "id": short,
        "transport": rt.get("transport") if present else None,
        "age_s": age if present else None,
        "ready_s": ready if present else None,
        "uptime_s": uptime_s,
        "accelerator": _configured_accel() if present else None,
        "accelerator_source": "configured" if present else None,
        "model": _configured_asr_model() if present else None,
        "vram": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_pct": None,
        "gpu_util": None,
        "gpu_util_pct": None,
        "temp_c": None,
        "power_w": None,
        "metrics_note": None,
    }
    st = (health or {}).get("stats") if health else None
    if present and isinstance(st, dict) and st.get("ok"):
        used, total = st.get("vram_used_mb"), st.get("vram_total_mb")
        if used is not None and total:
            data["vram_used_mb"] = used
            data["vram_total_mb"] = total
            data["vram_pct"] = round(100.0 * float(used) / float(total), 1)
            data["vram"] = "%d / %d MB" % (round(float(used)), round(float(total)))
        if st.get("gpu_util_pct") is not None:
            data["gpu_util_pct"] = float(st["gpu_util_pct"])
            data["gpu_util"] = "%d%%" % round(float(st["gpu_util_pct"]))
        if st.get("temp_c") is not None:
            data["temp_c"] = float(st["temp_c"])
        if st.get("power_w") is not None:
            data["power_w"] = float(st["power_w"])
    elif present:
        data["metrics_note"] = "VRAM / GPU 使用率は、このランタイムではまだ取れません（再作成後に表示）"
    return data

def build_status() -> dict:
    ev = parse_runtime_events()
    health = None
    health_err = None
    try:
        health = gw_get("/health", timeout=6)
    except Exception as e:
        health_err = type(e).__name__
    jobs = collect_jobs(0)
    phase = runtime_phase(health, ev)
    cd = idle_countdown(health, phase)
    last_err = None
    if health and health.get("last_error"):
        raw = str(health["last_error"])
        # "2026-11-29 13:45:39 setup: ..." — timestamp is UTC on this host
        m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s+(.*)$", raw)
        if m:
            ts = parse_log_ts(m.group(1))
            last_err = {"time_jst": fmt_jst(ts), "message": sanitize_error(m.group(2)) or sanitize_error(raw)}
        else:
            last_err = {"time_jst": None, "message": sanitize_error(raw)}
    unit = gateway_unit_info()
    with _lock:
        warm = {
            "cooldown_s": WARM_COOLDOWN_S,
            "last_at": _warm["last_at"] or None,
            "last_jst": fmt_jst(_warm["last_at"]) if _warm["last_at"] else None,
            "busy": _warm["busy"],
            "last_result": _warm["last_result"],
            "wait_s": max(0, int(WARM_COOLDOWN_S - (time.time() - _warm["last_at"]))) if _warm["last_at"] else 0,
        }
    can_warm = (
        phase["code"] == "none"
        and not warm["busy"]
        and warm["wait_s"] == 0
        and (health is not None)
        and not (health or {}).get("runtime")
        and not (health or {}).get("inflight")
    )
    # events for the feed — Japanese short labels, no filenames
    feed = []
    labels = {
        "attempt": lambda e: f"確保リトライ {e.get('n')}回目" + ("（Precondition）" if e.get("precondition") else ""),
        "precondition": lambda e: "Precondition エラー",
        "created": lambda e: "ランタイムを作成した",
        "ready": lambda e: f"ランタイム準備完了（{e.get('ready_s')}秒）",
        "deleted": lambda e: "ランタイムを削除した" + (f"（{e.get('why')}）" if e.get("why") else ""),
        "setup_failed": lambda e: f"確保失敗（{e.get('n')}回）",
        "queued": lambda e: f"ジョブ {e.get('id')} を受け付け",
        "completed": lambda e: f"ジョブ {e.get('id')} が完了",
        "job_failed": lambda e: f"ジョブ {e.get('id')} が失敗" + (f"（{e['error']}）" if e.get("error") else ""),
    }
    for e in ev.get("events") or []:
        fn = labels.get(e.get("kind"))
        if not fn:
            continue
        feed.append({"time_jst": e.get("time_jst"), "text": fn(e), "kind": e.get("kind")})
    return {
        "ok": health is not None,
        "generated_jst": fmt_jst(time.time()),
        "phase": phase,
        "countdown": cd,
        "health": {
            "ok": bool(health and health.get("ok")),
            "inflight": (health or {}).get("inflight"),
            "requests": (health or {}).get("requests"),
            "idle_s": (health or {}).get("idle_s"),
            "idle_timeout_s": (health or {}).get("idle_timeout_s"),
            "error": health_err,
        },
        "jobs": {"queued": jobs.get("queued"), "processing": jobs.get("processing")},
        "runtime": runtime_detail(health, phase),
        "last_error": last_err,
        "attempts": {
            "current": ev.get("last_attempt") if phase["code"] == "acquiring" else ev.get("last_attempt"),
            "current_jst": ev.get("last_attempt_jst"),
            "last_precondition_jst": ev.get("last_precond_jst"),
        },
        "gateway": unit,
        "page_uptime_s": int(time.time() - STARTED),
        "colab": colab_snapshot(),
        "drive": drive_upload_status(),
        "warm": {**warm, "allowed": can_warm},
        "events": feed,
    }

# ---------------- warmup ----------------
def _do_warm():
    try:
        wav = silent_wav(0.5)
        boundary = "----SttStatusWarm" + str(int(time.time()))
        filename = "warmup-silence.wav"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="model"\r\n\r\nhaas-ja-v1.0\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav + f"\r\n--{boundary}--\r\n".encode()
        req = Request(
            GW_BASE + "/v1/audio/transcriptions",
            data=body, method="POST",
            headers={
                "Authorization": "Bearer " + api_key(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "x-auday-async": "1",
            },
        )
        with urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            code = r.status
        info = {"ok": True, "http": code, "at_jst": fmt_jst(time.time())}
        try:
            js = json.loads(raw)
            if isinstance(js, dict) and js.get("task_id"):
                info["job_id"] = str(js["task_id"])[:8]
        except Exception:
            pass
        with _lock:
            _warm["last_result"] = info
            _warm["busy"] = False
    except HTTPError as e:
        with _lock:
            _warm["last_result"] = {"ok": False, "http": e.code, "error": "HTTP %s" % e.code, "at_jst": fmt_jst(time.time())}
            _warm["busy"] = False
    except Exception as e:
        with _lock:
            _warm["last_result"] = {"ok": False, "error": type(e).__name__, "at_jst": fmt_jst(time.time())}
            _warm["busy"] = False

def try_warm() -> tuple[int, dict]:
    # re-check live state
    try:
        st = build_status()
    except Exception as e:
        return 500, {"ok": False, "error": type(e).__name__}
    if not st["warm"]["allowed"]:
        reason = "not_allowed"
        if st["phase"]["code"] in ("running", "setting_up", "acquiring"):
            reason = "runtime_busy"
        elif st["warm"]["busy"]:
            reason = "in_progress"
        elif st["warm"]["wait_s"] > 0:
            reason = "cooldown"
        return 409, {"ok": False, "reason": reason, "wait_s": st["warm"]["wait_s"], "phase": st["phase"]["code"]}
    with _lock:
        _warm["last_at"] = time.time()
        _warm["busy"] = True
        _warm["last_result"] = {"ok": True, "started": True, "at_jst": fmt_jst(time.time())}
    threading.Thread(target=_do_warm, name="stt-warm", daemon=True).start()
    return 202, {"ok": True, "started": True}

# ---------------- HTTP ----------------
HTML = r"""
<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#000000">
<title>STT ゲートウェイ状況</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Noto+Serif+Display:wght@900&family=Saira+Extra+Condensed:wght@600;700;800&family=Shippori+Mincho+B1:wght@600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --void: #000000;
    --panel: #080806;
    --text: #e8e4d8;
    --muted: #8a7a58;
    --line: rgba(255,152,48,0.45);
    --orange: #ff9830;
    --orange-hot: #ffcc50;
    --green: #50ff50;
    --green-dim: #30bb30;
    --red: #ff3030;
    --cyan: #20f0ff;
    --steel: #d8d8d0;
    --btn-off: #12100c;
    --mincho: "Shippori Mincho B1", "Hiragino Mincho ProN", "Yu Mincho", "Noto Serif JP", serif;
    --display: "Noto Serif Display", "Noto Serif JP", var(--mincho);
    --stamp: "Saira Extra Condensed", "Arial Narrow", Impact, sans-serif;
    --mono: "JetBrains Mono", ui-monospace, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Noto Sans JP", sans-serif;
  }
  *, *::before, *::after { box-sizing: border-box; border-radius: 0 !important; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    margin: 0; overflow-x: hidden; color: var(--text);
    font: 15px/1.4 var(--sans);
    padding: env(safe-area-inset-top) env(safe-area-inset-right) calc(28px + env(safe-area-inset-bottom)) env(safe-area-inset-left);
    background-color: var(--void);
    background-image:
      linear-gradient(rgba(255,152,48,0.05) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,152,48,0.05) 1px, transparent 1px),
      radial-gradient(ellipse at 50% 0%, rgba(255,80,0,0.12), transparent 55%);
    background-size: 16px 16px, 16px 16px, 100% 60vh;
    animation: phosphor 4s linear infinite;
  }
  body::before {
    content: "";
    pointer-events: none;
    position: fixed; inset: 0; z-index: 90;
    background:
      repeating-linear-gradient(to bottom, rgba(0,0,0,0) 0 2px, rgba(0,0,0,0.18) 2px 3px);
    mix-blend-mode: multiply;
  }
  body::after {
    content: "";
    pointer-events: none;
    position: fixed; inset: 0; z-index: 91;
    background: radial-gradient(ellipse at center, transparent 50%, rgba(0,0,0,0.55) 100%);
  }
  @keyframes phosphor { 0%,100% { filter: none; } 50% { filter: brightness(1.04); } }
  @media (prefers-reduced-motion: reduce) {
    body { animation: none; }
    .limit.danger.flash .seg i.on,
    .limit.danger.flash .colon::before,
    .limit.danger.flash .colon::after,
    .em-band, .blink { animation: none !important; }
  }

  header { position: sticky; top: 0; z-index: 5; background: #000; padding: 10px 14px 0; }
  .stamp {
    font-family: var(--stamp); font-weight: 800; letter-spacing: 0.28em;
    text-transform: uppercase; color: var(--orange); font-size: 0.85rem; line-height: 1;
  }
  .stamp.sm { font-size: 0.7rem; letter-spacing: 0.22em; }
  .kata { font-family: var(--mincho); font-size: 0.62rem; letter-spacing: 0.2em; color: var(--muted); }
  h1 {
    font-family: var(--mincho); font-weight: 800; margin: 2px 0 0;
    font-size: 2.15rem; line-height: 0.9; letter-spacing: -0.08em;
    transform: scaleX(0.78); transform-origin: left center;
    width: 128%; color: #fff;
  }
  .sub { color: var(--muted); font-size: 0.72rem; font-family: var(--mono); }
  .hazard {
    height: 10px; margin: 10px -14px 0;
    background: repeating-linear-gradient(-45deg, var(--orange) 0 10px, #000 10px 20px);
  }
  .hazard.red {
    background: repeating-linear-gradient(-45deg, var(--red) 0 10px, #000 10px 20px);
    animation: tape 0.6s linear infinite;
  }
  @keyframes tape { to { background-position: 28px 0; } }

  .em-band {
    display: none;
    background: var(--red); color: #000;
    font-family: var(--stamp); font-weight: 800; letter-spacing: 0.18em;
    text-transform: uppercase; text-align: center;
    padding: 8px 10px; font-size: 1.35rem; line-height: 1.1;
    animation: evflash 0.55s steps(2,end) infinite;
  }
  .em-band .jp { display: block; font-family: var(--mincho); font-weight: 800; font-size: 0.95rem; letter-spacing: 0.2em; }
  .em-band.show { display: block; }
  .em-band.stop { background: #1a0000; color: var(--red); animation: none; border-top: 2px solid var(--red); border-bottom: 2px solid var(--red); }

  main { padding: 0 14px; max-width: 720px; margin: 0 auto; }
  .card { padding: 14px 0; border-bottom: 1px solid var(--line); }
  .panel {
    position: relative;
    border: 1px solid var(--orange);
    padding: 14px 12px 12px;
    background: rgba(0,0,0,0.72);
  }
  .panel::before, .panel::after,
  .panel .br, .panel .bl {
    content: ""; position: absolute; width: 12px; height: 12px;
    border: 2px solid var(--orange-hot); pointer-events: none;
  }
  .panel::before { top: -1px; left: -1px; border-right: 0; border-bottom: 0; }
  .panel::after { top: -1px; right: -1px; border-left: 0; border-bottom: 0; }
  .panel .br { bottom: -1px; right: -1px; border-left: 0; border-top: 0; }
  .panel .bl { bottom: -1px; left: -1px; border-right: 0; border-top: 0; }
  .tag {
    position: absolute; top: -0.55em; left: 10px; padding: 0 6px;
    background: #000; color: var(--orange);
    font-family: var(--stamp); font-weight: 700; letter-spacing: 0.2em;
    font-size: 0.7rem;
  }
  .label {
    color: var(--orange); font-family: var(--stamp); font-weight: 700;
    font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase; margin-bottom: 2px;
  }
  .row { display: flex; justify-content: space-between; gap: 10px; align-items: flex-start; }
  .row > div { min-width: 0; flex: 1; }
  .pill {
    display: inline-block; padding: 3px 8px; border: 1px solid var(--line);
    font-family: var(--stamp); font-weight: 800; font-size: 0.85rem;
    letter-spacing: 0.12em; line-height: 1.15; white-space: nowrap;
    text-transform: uppercase; flex: 0 0 auto;
  }
  .ok { color: var(--green); border-color: var(--green); }
  .warn { color: var(--orange-hot); border-color: var(--orange); }
  .bad { color: var(--red); border-color: var(--red); }
  .muted { color: var(--muted); border-color: var(--line); }
  .info { color: var(--cyan); border-color: var(--cyan); }
  .big {
    font-family: var(--mincho); font-weight: 800; font-size: 1.7rem;
    letter-spacing: -0.04em; line-height: 1.05;
    transform: scaleX(0.84); transform-origin: left center;
    font-variant-numeric: tabular-nums; color: #fff;
  }
  .hero-status .big { font-size: 2.35rem; }
  .mono { font-family: var(--mono); font-size: 0.82rem; font-variant-numeric: tabular-nums; word-break: break-all; color: var(--green); }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px 12px; }
  .grid > div { min-width: 0; }
  .span-2 { grid-column: 1 / -1; }

  button {
    appearance: none; -webkit-appearance: none;
    border: 2px solid var(--orange); width: 100%;
    min-height: 58px; padding: 12px 14px;
    font-family: var(--mincho); font-size: 1.25rem; font-weight: 800;
    letter-spacing: 0.16em; color: #000; background: var(--orange);
    cursor: pointer; line-height: 1.15;
    transform: scaleX(0.96);
  }
  button .btn-eng {
    display: block; font-family: var(--stamp); font-size: 0.8rem;
    letter-spacing: 0.28em; font-weight: 700; margin-top: 2px;
  }
  button:disabled { background: var(--btn-off); color: var(--muted); border-color: #3a2a18; cursor: not-allowed; transform: none; }
  button:active:not(:disabled) { opacity: 0.85; }

  .feed { list-style: none; margin: 0; padding: 0; font-size: 0.82rem; font-family: var(--mono); }
  .feed li { display: flex; gap: 10px; padding: 7px 0; border-bottom: 1px solid rgba(255,152,48,0.2); min-width: 0; }
  .feed li:last-child { border-bottom: 0; }
  .feed time { color: var(--muted); flex: 0 0 4.8em; font-variant-numeric: tabular-nums; }
  .feed span { min-width: 0; word-break: break-word; color: var(--steel); }
  .note { color: var(--muted); font-size: 0.75rem; margin: 8px 0 0; word-break: break-word; }
  .err { color: var(--red); }

  /* Gauges — sync-rate style */
  .gauges { display: grid; gap: 10px; margin-top: 14px; }
  .gauge .g-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .gauge .g-val { font-family: var(--mono); color: var(--green); font-weight: 700; font-variant-numeric: tabular-nums; font-size: 0.95rem; }
  .g-track {
    position: relative; height: 10px; margin-top: 4px;
    border: 1px solid var(--orange); background: #000;
  }
  .g-fill { position: absolute; left: 0; top: 0; bottom: 0; width: 0; background: var(--orange); }
  .g-fill.hot { background: var(--red); }
  .g-fill.ok { background: var(--green); }
  .g-ticks { position: absolute; inset: 0; pointer-events: none;
    background: repeating-linear-gradient(90deg, transparent 0 9%, rgba(0,0,0,0.7) 9% 10%);
  }

  /* 7-seg timer */
  .limit { text-align: center; padding: 16px 8px 14px; margin-top: 12px; }
  .limit .jp {
    font-family: var(--mincho); font-weight: 800; font-size: 1.55rem;
    letter-spacing: 0.12em; margin: 2px 0 12px; color: var(--orange);
    transform: scaleX(0.8); transform-origin: center;
  }
  .limit.danger .jp { color: var(--red); }
  .limit.stopped .jp { color: var(--muted); }
  .seg-row { display: flex; justify-content: center; align-items: center; gap: 4px; min-height: 74px; }
  .seg { position: relative; width: 32px; height: 64px; display: inline-block; }
  .seg i { position: absolute; background: #241408; display: block; }
  .seg i.on { background: var(--orange); box-shadow: 0 0 7px rgba(255,120,0,0.85); }
  .limit.danger .seg i.on { background: var(--red); box-shadow: 0 0 8px rgba(255,30,10,0.9); }
  .seg .a, .seg .d, .seg .g { height: 6px; left: 5px; right: 5px; }
  .seg .a { top: 0; } .seg .g { top: 29px; } .seg .d { bottom: 0; }
  .seg .b, .seg .c, .seg .e, .seg .f { width: 6px; }
  .seg .b, .seg .f { top: 5px; height: 25px; }
  .seg .c, .seg .e { bottom: 5px; height: 25px; }
  .seg .b, .seg .c { right: 0; } .seg .e, .seg .f { left: 0; }
  .colon { width: 10px; height: 64px; position: relative; flex: 0 0 10px; }
  .colon::before, .colon::after {
    content: ""; position: absolute; left: 2px; width: 6px; height: 6px;
    background: var(--orange); box-shadow: 0 0 6px rgba(255,120,0,0.8);
  }
  .colon::before { top: 16px; } .colon::after { bottom: 16px; }
  .limit.danger .colon::before, .limit.danger .colon::after { background: var(--red); }
  .limit.stopped .seg-row { display: none; }
  .stopped-msg { display: none; padding: 8px 0 4px; }
  .limit.stopped .stopped-msg { display: block; }
  .stopped-msg .en { font-family: var(--stamp); font-size: 1.1rem; letter-spacing: 0.28em; color: var(--red); font-weight: 800; }
  .stopped-msg .jp {
    font-family: var(--mincho); font-weight: 800; font-size: 2.2rem;
    letter-spacing: 0.12em; color: var(--red); margin: 2px 0 0;
    transform: scaleX(0.8); transform-origin: center;
  }
  .limit.danger.flash .seg i.on,
  .limit.danger.flash .colon::before,
  .limit.danger.flash .colon::after,
  .limit.danger.flash .jp { animation: evflash 0.7s steps(2,end) infinite; }
  @keyframes evflash { 0%,49% { opacity: 1; } 50%,100% { opacity: 0.16; } }
  @media (max-width: 400px) {
    .seg { width: 28px; height: 56px; }
    .seg .b,.seg .f,.seg .c,.seg .e { height: 21px; }
    .seg .g { top: 25px; }
    .colon { height: 56px; }
    h1 { font-size: 1.85rem; }
  }
  @media (min-width: 561px) {
    .seg { width: 40px; height: 74px; }
    .seg .g { top: 34px; }
    .seg .b,.seg .f,.seg .c,.seg .e { height: 29px; }
    .colon { height: 74px; }
  }
</style>
</head>
<body>
<header>
  <div class="stamp sm">STT MONITOR  //  SPECIAL AGENCY</div>
  <h1>ゲートウェイ状況</h1>
  <div class="sub">AUTO REFRESH 5s　<span id="gen">—</span></div>
  <div class="hazard" id="hazard"></div>
</header>
<div class="em-band" id="em-band"><span id="em-en">EMERGENCY</span><span class="jp" id="em-jp">活動限界接近</span></div>
<main>
  <section class="card" style="border-bottom:0;padding-bottom:0;">
    <div class="panel limit" id="limit">
      <div class="br"></div><div class="bl"></div>
      <div class="tag">INTERNAL TIMER</div>
      <div class="stamp sm">ACTIVE TIME REMAINING</div>
      <div class="jp">活動限界まで</div>
      <div id="seg-row" class="seg-row" aria-live="polite"></div>
      <div class="stopped-msg" id="stopped-msg">
        <div class="en">ACTIVITY STOPPED</div>
        <div class="jp">活動停止</div>
      </div>
      <div id="cd-sub" class="sub" style="margin-top:8px"></div>
    </div>
  </section>

  <section class="card">
    <div class="panel hero-status">
      <div class="br"></div><div class="bl"></div>
      <div class="tag">STATUS</div>
      <div class="row">
        <div>
          <div class="stamp sm" id="phase-eng">PATTERN —</div>
          <div id="phase-label" class="big">…</div>
          <div id="phase-detail" class="sub"></div>
        </div>
        <span id="phase-pill" class="pill muted">…</span>
      </div>
      <div class="grid" style="margin-top:14px">
        <div>
          <div class="label">ACCELERATOR</div>
          <div id="rt-accel" class="big">—</div>
          <div id="rt-accel-sub" class="sub"></div>
        </div>
        <div>
          <div class="label">UPTIME</div>
          <div id="rt-up" class="big">—</div>
          <div id="rt-up-sub" class="sub"></div>
        </div>
        <div class="span-2">
          <div class="label">RUNTIME ID</div>
          <div id="rt-id" class="mono">—</div>
        </div>
        <div class="span-2">
          <div class="label">ASR MODEL</div>
          <div id="rt-model" class="mono">—</div>
        </div>
      </div>
      <div class="gauges">
        <div class="gauge">
          <div class="g-head"><div class="label">VRAM  <span class="kata">メモリ</span></div><div class="g-val" id="rt-vram">—</div></div>
          <div class="g-track"><div class="g-fill" id="rt-vram-bar"></div><div class="g-ticks"></div></div>
        </div>
        <div class="gauge">
          <div class="g-head"><div class="label">GPU UTIL  <span class="kata">シンクロ率</span></div><div class="g-val" id="rt-gpu">—</div></div>
          <div class="g-track"><div class="g-fill" id="rt-gpu-bar"></div><div class="g-ticks"></div></div>
        </div>
        <div class="grid">
          <div>
            <div class="label">TEMP / POWER</div>
            <div id="rt-thermo" class="mono">—</div>
          </div>
          <div>
            <div class="label">CU RATE</div>
            <div id="cu-rate" class="big">—</div>
            <div id="cu-rate-sub" class="sub"></div>
          </div>
        </div>
      </div>
      <p class="note" id="rt-note"></p>
    </div>
  </section>

  <section class="card">
    <button id="warm" type="button" disabled>事前に起動<span class="btn-eng">STANDBY START</span></button>
    <p class="note" id="warm-note">ランタイムがないときだけ使えます。無音0.5秒を1件送って起動します（60秒に1回まで）。</p>
  </section>

  <section class="card">
    <div class="stamp sm" style="margin-bottom:10px">QUEUE  //  COMPUTE</div>
    <div class="grid">
      <div><div class="label">処理中</div><div id="inflight" class="big">—</div></div>
      <div><div class="label">待ち（キュー）</div><div id="queued" class="big">—</div></div>
      <div>
        <div class="label">RETRY</div>
        <div id="attempt" class="big">—</div>
        <div id="attempt-sub" class="sub"></div>
      </div>
      <div><div class="label">COLAB 割当</div><div id="colab" class="big">—</div></div>
      <div class="span-2"><div class="label">直近のエラー</div><div id="lasterr" style="font-size:0.95rem">なし</div></div>
      <div><div class="label">CU残量</div><div id="cu" class="big">—</div><div id="cu-fetched" class="sub"></div></div>
    </div>
    <p class="note" id="cu-note"></p>
  </section>

  <section class="card">
    <div class="stamp sm" style="margin-bottom:10px">ARCHIVE  //  DRIVE</div>
    <div class="grid">
      <div><div class="label">未アップロード</div><div id="drv-pending" class="big">—</div></div>
      <div class="span-2"><div class="label">直近の成功</div><div id="drv-last" style="font-size:0.95rem">—</div><div id="drv-last-sub" class="sub"></div></div>
      <div class="span-2"><div class="label">保存先</div><div id="drv-acct" style="font-size:0.9rem">—</div></div>
    </div>
    <p class="note err" id="drv-err"></p>
  </section>

  <section class="card">
    <div class="stamp sm" style="margin-bottom:8px">EVENT LOG</div>
    <ul class="feed" id="feed"></ul>
  </section>

  <section class="card">
    <div class="grid">
      <div><div class="label">ゲートウェイ稼働</div><div id="gw-up" class="mono">—</div></div>
      <div><div class="label">このページ稼働</div><div id="page-up" class="mono">—</div></div>
    </div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
const phaseClass = {running:"ok", setting_up:"info", acquiring:"warn", none:"muted"};
const phaseEng = {running:"PATTERN GREEN", setting_up:"PATTERN ORANGE", acquiring:"PATTERN ORANGE", none:"PATTERN BLUE"};
const SEGMAP = {0:"abcdef",1:"bc",2:"abdeg",3:"abcdg",4:"bcfg",5:"acdfg",6:"acdefg",7:"abc",8:"abcdefg",9:"abcdfg"};
function uptime(s){ if(s==null) return "—"; s=s|0; const h=Math.floor(s/3600), m=Math.floor((s%3600)/60); return (h?h+"時間 ":"")+m+"分"; }

let cdSync = {state:"stopped", remainMs:0, at:0, timeoutMs:600000};

function makeSeg(){
  const el = document.createElement("span");
  el.className = "seg";
  for (const id of "abcdefg") {
    const i = document.createElement("i");
    i.className = id;
    el.appendChild(i);
  }
  return el;
}
function setSeg(el, ch){
  const bits = SEGMAP[ch] || "";
  for (const id of "abcdefg") el.querySelector("."+id).classList.toggle("on", bits.includes(id));
}
function buildSegRow(){
  const row = $("seg-row");
  if (row.dataset.ready) return;
  row.innerHTML = "";
  ["m0","m1","colon","s0","s1","colon","cs0","cs1"].forEach(k => {
    if (k==="colon") {
      const col = document.createElement("span");
      col.className = "colon";
      row.appendChild(col);
    } else {
      const d = makeSeg();
      d.dataset.k = k;
      row.appendChild(d);
    }
  });
  row.dataset.ready = "1";
}
function paintTime(ms){
  buildSegRow();
  ms = Math.max(0, ms|0);
  const cs = Math.floor(ms / 10) % 100;
  const totalSec = Math.floor(ms / 1000);
  const s = totalSec % 60;
  const m = Math.floor(totalSec / 60) % 100;
  const digits = [Math.floor(m/10), m%10, Math.floor(s/10), s%10, Math.floor(cs/10), cs%10];
  $("seg-row").querySelectorAll(".seg").forEach((el,i) => setSeg(el, digits[i]));
}
function setBand(kind){
  const band = $("em-band");
  const hz = $("hazard");
  band.classList.remove("show","stop");
  hz.classList.remove("red");
  if (kind === "emergency") {
    band.classList.add("show");
    $("em-en").textContent = "EMERGENCY";
    $("em-jp").textContent = "活動限界接近";
    hz.classList.add("red");
  } else if (kind === "stopped") {
    band.classList.add("show","stop");
    $("em-en").textContent = "ACTIVITY STOPPED";
    $("em-jp").textContent = "活動停止";
  }
}
function applyLimitClass(state, remainMs){
  const box = $("limit");
  box.classList.toggle("stopped", state === "stopped");
  const danger = state === "counting" && remainMs < 60000;
  box.classList.toggle("danger", danger);
  box.classList.toggle("flash", danger);
  if (state === "stopped") setBand("stopped");
  else if (danger) setBand("emergency");
  else setBand(null);
}
function tickCd(){
  const st = cdSync.state;
  let ms = cdSync.remainMs;
  if (st === "counting") ms = Math.max(0, cdSync.remainMs - (performance.now() - cdSync.at));
  applyLimitClass(st, ms);
  if (st !== "stopped") paintTime(ms);
  requestAnimationFrame(tickCd);
}
function setBar(id, pct){
  const el = $(id);
  if (!el) return;
  if (pct==null || isNaN(pct)) { el.style.width = "0"; el.className = "g-fill"; return; }
  const v = Math.max(0, Math.min(100, pct));
  el.style.width = v + "%";
  el.className = "g-fill" + (v >= 85 ? " hot" : (v < 50 ? " ok" : ""));
}

async function refresh(){
  try {
    const r = await fetch("/api/status", {cache:"no-store"});
    const d = await r.json();
    render(d);
  } catch(e) {
    $("gen").textContent = "取得に失敗 " + new Date().toLocaleTimeString("ja-JP");
  }
}
function render(d){
  $("gen").textContent = (d.generated_jst || "") + " JST";
  const ph = d.phase || {};
  $("phase-label").textContent = ph.label || "ランタイムなし";
  $("phase-eng").textContent = phaseEng[ph.code] || "STATUS";
  const pill = $("phase-pill");
  pill.textContent = phaseEng[ph.code] || (ph.label || "—");
  pill.className = "pill " + (phaseClass[ph.code] || "muted");

  const rt = d.runtime || {};
  const present = !!rt.present;
  if (!present) {
    $("phase-detail").textContent = ph.code === "acquiring" || ph.code === "setting_up" ? (function(){
      let detail = [];
      if (ph.name) detail.push(String(ph.name).replace(/^runtimes\//,""));
      if (ph.for_s!=null) detail.push("この状態 "+uptime(ph.for_s));
      return detail.join(" ・ ");
    })() : "";
    $("rt-accel").textContent = "—";
    $("rt-accel-sub").textContent = "";
    $("rt-up").textContent = "—";
    $("rt-up-sub").textContent = "";
    $("rt-id").textContent = "—";
    $("rt-model").textContent = "—";
    $("rt-vram").textContent = "—";
    $("rt-gpu").textContent = "—";
    $("rt-thermo").textContent = "—";
    $("rt-note").textContent = "";
    setBar("rt-vram-bar", null);
    setBar("rt-gpu-bar", null);
  } else {
    let detail = [];
    if (rt.transport) detail.push(rt.transport);
    if (rt.ready_s!=null) detail.push("準備 "+rt.ready_s+"秒");
    $("phase-detail").textContent = detail.join(" ・ ");
    $("rt-accel").textContent = rt.accelerator || "—";
    $("rt-accel-sub").textContent = rt.accelerator_source === "configured" ? "ゲートウェイ設定" : "";
    $("rt-up").textContent = rt.uptime_s!=null ? uptime(rt.uptime_s) : "—";
    $("rt-up-sub").textContent = rt.age_s!=null ? ("作成から "+uptime(rt.age_s)) : "";
    $("rt-id").textContent = rt.id || "—";
    $("rt-model").textContent = rt.model || "—";
    $("rt-vram").textContent = rt.vram || "—";
    $("rt-gpu").textContent = rt.gpu_util || "—";
    const th = [];
    if (rt.temp_c!=null) th.push(Math.round(rt.temp_c) + "°C");
    if (rt.power_w!=null) th.push(Math.round(rt.power_w) + " W");
    $("rt-thermo").textContent = th.length ? th.join("  /  ") : "—";
    $("rt-note").textContent = rt.metrics_note || "";
    setBar("rt-vram-bar", rt.vram_pct);
    setBar("rt-gpu-bar", rt.gpu_util_pct);
  }

  const cd = d.countdown || {};
  if (cd.state === "stopped") {
    cdSync = {state:"stopped", remainMs:0, at:performance.now(), timeoutMs:(cd.timeout_s||600)*1000};
    $("cd-sub").textContent = "";
    applyLimitClass("stopped", 0);
  } else if (cd.state === "paused") {
    const remain = (cd.timeout_s||600)*1000;
    cdSync = {state:"paused", remainMs:remain, at:performance.now(), timeoutMs:remain};
    $("cd-sub").textContent = cd.label || "処理中（完了後にカウント開始）";
    paintTime(remain);
    applyLimitClass("paused", remain);
  } else {
    const remain = Math.max(0, (cd.remain_s||0)*1000);
    cdSync = {state:"counting", remainMs:remain, at:performance.now(), timeoutMs:(cd.timeout_s||600)*1000};
    $("cd-sub").textContent = cd.deadline_jst ? ("目安 " + cd.deadline_jst.slice(11) + " JST") : "";
    paintTime(remain);
    applyLimitClass("counting", remain);
  }

  const at = d.attempts || {};
  if (ph.code === "acquiring" && at.current) {
    $("attempt").textContent = at.current + "回目";
    $("attempt-sub").textContent = at.current_jst ? (at.current_jst.slice(11) + " JST") : "";
  } else {
    $("attempt").textContent = at.current ? (at.current + "回") : "—";
    $("attempt-sub").textContent = at.last_precondition_jst ? ("前回 Precondition " + at.last_precondition_jst.slice(11)) : "今回の確保はまだ";
  }

  $("inflight").textContent = (d.health && d.health.inflight!=null) ? d.health.inflight : "—";
  $("queued").textContent = (d.jobs && d.jobs.queued!=null) ? d.jobs.queued : "—";
  const le = d.last_error;
  if (le && le.message) {
    $("lasterr").innerHTML = '<span class="err">' + escapeHtml(le.message) + "</span><div class='sub'>" + escapeHtml(le.time_jst||"") + "</div>";
  } else { $("lasterr").textContent = "なし"; }

  const col = d.colab || {};
  if (col.balance!=null) {
    $("cu").textContent = Number(col.balance).toFixed(2);
    $("cu-fetched").textContent = col.fetched_jst ? (col.fetched_jst.slice(11) + " JST 取得") : "";
    $("cu-note").textContent = "";
  } else {
    $("cu").textContent = "—";
    $("cu-fetched").textContent = "";
    $("cu-note").textContent = col.balance_note || "";
  }
  if (col.rate_hourly==null) { $("cu-rate").textContent = "—"; $("cu-rate-sub").textContent = ""; }
  else { $("cu-rate").textContent = Number(col.rate_hourly).toFixed(2); $("cu-rate-sub").textContent = "CU/時"; }
  $("colab").textContent = col.assignments==null ? "—" : col.assignments;

  const feed = $("feed"); feed.innerHTML = "";
  const evs = (d.events||[]).slice().reverse();
  for (const e of evs) {
    const li = document.createElement("li");
    li.innerHTML = "<time>"+escapeHtml(e.time_jst||"")+"</time><span>"+escapeHtml(e.text||"")+"</span>";
    feed.appendChild(li);
  }
  const drv = d.drive || {};
  $("drv-pending").textContent = (drv.pending==null) ? "—" : drv.pending;
  const drvParts = [];
  if (drv.last_ok_jst) drvParts.push(drv.last_ok_jst + " JST");
  if (drv.last_size) drvParts.push(drv.last_size);
  else if (drv.last_bytes!=null) drvParts.push(drv.last_bytes + " B");
  if (drv.last_job_id) drvParts.push(drv.last_job_id);
  $("drv-last").textContent = drvParts.length ? drvParts.join(" ・ ") : "まだない";
  $("drv-last-sub").textContent = "";
  $("drv-acct").textContent = drv.account || "—";
  $("drv-err").textContent = drv.last_error ? ("失敗: " + drv.last_error + (drv.last_error_jst ? " ("+drv.last_error_jst+")" : "")) : "";

  $("gw-up").textContent = (d.gateway && d.gateway.uptime_s!=null) ? uptime(d.gateway.uptime_s) : "—";
  $("page-up").textContent = uptime(d.page_uptime_s);

  const btn = $("warm");
  const note = $("warm-note");
  const w = d.warm || {};
  if (w.allowed) { btn.disabled = false; note.textContent = "ランタイムを先に起動します。無音0.5秒を1件送ります（60秒に1回まで）。"; }
  else {
    btn.disabled = true;
    if (ph.code === "running") note.textContent = "すでにランタイムが動いているので、今は押せません。";
    else if (ph.code === "acquiring" || ph.code === "setting_up") note.textContent = "いま確保またはセットアップ中なので、今は押せません。";
    else if (w.busy) note.textContent = "起動リクエストを送りました。状況が更新されるまで待ってください。";
    else if (w.wait_s > 0) note.textContent = "連続防止のため、あと "+w.wait_s+" 秒待ってください。";
    else note.textContent = "ランタイムがないときだけ使えます。";
  }
  if (w.last_result && w.last_result.job_id) {
    note.textContent += " 直近の起動ジョブ: " + w.last_result.job_id + "。";
  } else if (w.last_result && w.last_result.error) {
    note.textContent += " 直近: " + w.last_result.error + "。";
  }
}
function escapeHtml(s){ return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

$("warm").addEventListener("click", async () => {
  $("warm").disabled = true;
  try {
    const r = await fetch("/api/warmup", {method:"POST"});
    const d = await r.json().catch(()=>({}));
    if (!r.ok && r.status !== 202) {
      $("warm-note").textContent = d.reason === "cooldown" ? ("あと "+(d.wait_s||0)+" 秒待ってください。") :
        d.reason === "runtime_busy" ? "いまランタイムがあるか、確保中です。" : "今は起動できません。";
    }
  } catch(e) {
    $("warm-note").textContent = "リクエストを送れませんでした。";
  }
  refresh();
});
buildSegRow();
tickCd();
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    server_version = "stt-status/1.0"

    def log_message(self, fmt, *args):
        # path only, no bodies or query
        import sys
        sys.stderr.write("%s %s\n" % (self.command, self.path.split("?", 1)[0]))

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
            return
        if path == "/api/status":
            try:
                self._send(200, build_status())
            except Exception:
                traceback.print_exc()
                self._send(500, {"ok": False, "error": "internal"})
            return
        if path in ("/health", "/api/health"):
            self._send(200, {"ok": True, "uptime_s": int(time.time() - STARTED)})
            return
        self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/warmup":
            # consume body if any (should be empty)
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            try:
                code, body = try_warm()
                self._send(code, body)
            except Exception:
                traceback.print_exc()
                self._send(500, {"ok": False, "error": "internal"})
            return
        self._send(404, {"ok": False, "error": "not found"})


def main():
    import sys
    # bind IPv4; Tailscale IPv4 is enough
    httpd = ThreadingHTTPServer((BIND, PORT), Handler)
    print("stt-status listening on %s:%d  gw=%s" % (BIND, PORT, GW_BASE), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
