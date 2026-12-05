#!/usr/bin/env python3
"""Upload Auday JSON from <STT_GATEWAY_HOME>/outbox/ to Google Drive. Never logs file contents."""
from __future__ import annotations

import json, os, re, sys, time, tempfile, threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from google.oauth2.credentials import Credentials
import google.auth.transport.requests as gr

JST = timezone(timedelta(hours=9), name="JST")
HOME = Path(os.environ.get("STT_GATEWAY_HOME", str(Path.home() / "stt-gateway")))
OUTBOX = Path(os.environ.get("STT_OUTBOX", str(HOME / "outbox")))
SENT = Path(os.environ.get("STT_OUTBOX_SENT", str(HOME / "sent")))
OAUTH = Path(os.environ.get("STT_DRIVE_OAUTH", str(Path.home() / "stt-drive-upload" / "drive_upload_oauth.json")))
STATUS = Path(os.environ.get("STT_DRIVE_STATUS", str(HOME / "outbox-status.json")))
CACHE = Path(os.environ.get("STT_DRIVE_FOLDER_CACHE", str(Path.home() / "stt-drive-upload" / "folder_cache.json")))
ROOT_NAME = os.environ.get("STT_DRIVE_ROOT_NAME", "Auday transcripts")
QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "")
POLL_S = float(os.environ.get("STT_DRIVE_POLL_S", "5"))
RETRY_S = float(os.environ.get("STT_DRIVE_RETRY_S", "20"))

DRIVE = "https://www.googleapis.com/drive/v3"
DRIVE_UP = "https://www.googleapis.com/upload/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"

_lock = threading.Lock()
_status = {
    "ok": False,
    "account": None,
    "root_id": None,
    "root_url": None,
    "pending": 0,
    "last_file": None,
    "last_ok_jst": None,
    "last_error": None,
    "last_error_jst": None,
}


def log(msg: str) -> None:
    ts = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    sys.stderr.write(f"{ts} JST {msg}\n")
    sys.stderr.flush()


def fmt_jst(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), JST).strftime("%Y-%m-%d %H:%M:%S")


def write_status(**kw) -> None:
    with _lock:
        _status.update(kw)
        _status["pending"] = len(list_pending())
        tmp = STATUS.with_suffix(".json.tmp")
        data = json.dumps(_status, ensure_ascii=False, indent=2)
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(data)
        os.replace(tmp, STATUS)
        try:
            os.chmod(STATUS, 0o644)
        except OSError:
            pass


def list_pending() -> list[Path]:
    if not OUTBOX.is_dir():
        return []
    return sorted(p for p in OUTBOX.iterdir() if p.is_file() and p.suffix == ".json" and not p.name.endswith(".tmp"))



AUD_TS = re.compile(r"auday_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})(?:\.(\d+))?Z", re.I)


def recording_date_jst(name: str, mtime: float | None = None) -> tuple[str, str, str]:
    """YYYY, MM, DD in JST from the recording timestamp in the filename (UTC Z). Fallback: mtime."""
    m = AUD_TS.search(name or "")
    if m:
        frac = (m.group(5) or "0").ljust(6, "0")[:6]
        dt = datetime.strptime(
            "%s %s:%s:%s.%s" % (m.group(1), m.group(2), m.group(3), m.group(4), frac),
            "%Y-%m-%d %H:%M:%S.%f",
        ).replace(tzinfo=timezone.utc).astimezone(JST)
        return dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")
    dt = datetime.fromtimestamp(mtime if mtime is not None else time.time(), JST)
    return dt.strftime("%Y"), dt.strftime("%m"), dt.strftime("%d")


class Drive:
    def __init__(self):
        if not OAUTH.is_file():
            raise FileNotFoundError("drive oauth missing")
        self._creds = Credentials.from_authorized_user_info(json.loads(OAUTH.read_text()))
        self.account = None
        self.root_id = None

    def _save_oauth(self) -> None:
        tmp = OAUTH.with_suffix(".json.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(self._creds.to_json())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, OAUTH)
        os.chmod(OAUTH, 0o600)

    def token(self) -> str:
        if not self._creds.valid:
            if not self._creds.refresh_token:
                raise RuntimeError("no refresh token")
            self._creds.refresh(gr.Request())
            self._save_oauth()
        return self._creds.token

    def headers(self, drive: bool = False) -> dict:
        h = {"Authorization": "Bearer " + self.token()}
        if drive and QUOTA_PROJECT:
            h["x-goog-user-project"] = QUOTA_PROJECT
        return h

    def drive_headers(self) -> dict:
        return self.headers(drive=True)

    def userinfo(self) -> str:
        r = requests.get("https://www.googleapis.com/oauth2/v2/userinfo", headers=self.headers(), timeout=20)
        r.raise_for_status()
        email = r.json().get("email") or ""
        self.account = email
        return email

    def _q(self, q: str, fields: str = "files(id,name,mimeType,parents)"):
        r = requests.get(f"{DRIVE}/files", headers=self.drive_headers(),
                         params={"q": q, "spaces": "drive", "fields": fields, "pageSize": 10}, timeout=30)
        r.raise_for_status()
        return r.json().get("files") or []

    def _mkdir(self, name: str, parent: str) -> str:
        r = requests.post(f"{DRIVE}/files", headers={**self.drive_headers(), "Content-Type": "application/json"},
                          json={"name": name, "mimeType": FOLDER_MIME, "parents": [parent]}, timeout=30)
        r.raise_for_status()
        fid = r.json()["id"]
        log("created folder %s id=%s parent=%s" % (name, fid, parent))
        return fid

    def ensure_child(self, name: str, parent: str) -> str:
        safe = name.replace("'", "\\'")
        files = self._q(f"name='{safe}' and '{parent}' in parents and mimeType='{FOLDER_MIME}' and trashed=false")
        if files:
            return files[0]["id"]
        return self._mkdir(name, parent)

    def ensure_root(self) -> str:
        if self.root_id:
            return self.root_id
        cache = {}
        if CACHE.is_file():
            try:
                cache = json.loads(CACHE.read_text())
            except Exception:
                cache = {}
        if cache.get("root_id") and cache.get("root_name") == ROOT_NAME:
            # verify still there
            r = requests.get(f"{DRIVE}/files/{cache['root_id']}", headers=self.drive_headers(),
                             params={"fields": "id,name,trashed"}, timeout=20)
            if r.ok and not r.json().get("trashed") and r.json().get("name") == ROOT_NAME:
                self.root_id = cache["root_id"]
                return self.root_id
        self.root_id = self.ensure_child(ROOT_NAME, "root")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(CACHE), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"root_id": self.root_id, "root_name": ROOT_NAME}, f)
        return self.root_id

    def ensure_day(self, y: str, m: str, d: str) -> str:
        yid = self.ensure_child(y, self.ensure_root())
        mid = self.ensure_child(m, yid)
        return self.ensure_child(d, mid)

    def upload(self, path: Path, folder_id: str) -> str:
        meta = {"name": path.name, "parents": [folder_id], "mimeType": "application/json"}
        # multipart: metadata + media
        boundary = "====sttjson===="
        data = path.read_bytes()
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode()
            + json.dumps(meta).encode("utf-8")
            + f"\r\n--{boundary}\r\nContent-Type: application/json\r\n\r\n".encode()
            + data
            + f"\r\n--{boundary}--\r\n".encode()
        )
        r = requests.post(
            f"{DRIVE_UP}/files?uploadType=multipart&fields=id,name,size,parents",
            headers={**self.drive_headers(), "Content-Type": f"multipart/related; boundary={boundary}"},
            data=body, timeout=60,
        )
        if not r.ok:
            raise RuntimeError("upload HTTP %s" % r.status_code)
        return r.json().get("id") or ""


def move_sent(path: Path, y: str, m: str, d: str) -> None:
    dest_dir = SENT / y / m / d
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / path.name
    os.replace(path, dest)


def process_one(drv: Drive, path: Path) -> None:
    size = path.stat().st_size
    mtime = path.stat().st_mtime
    if not AUD_TS.search(path.name or ""):
        # Tests/warmups have no Auday recording timestamp. Do not save them to Drive.
        y, m, d = recording_date_jst(path.name, mtime)
        move_sent(path, y, m, d)
        log("skipped non-auday %s size=%d" % (path.name, size))
        return
    y, m, d = recording_date_jst(path.name, mtime)
    folder = drv.ensure_day(y, m, d)
    fid = drv.upload(path, folder)
    move_sent(path, y, m, d)
    log("uploaded %s size=%d drive_id=%s day=%s/%s/%s" % (path.name, size, fid, y, m, d))
    write_status(ok=True, last_file=path.name, last_ok_jst=fmt_jst(), last_error=None,
                 account=drv.account, root_id=drv.root_id,
                 root_url=("https://drive.google.com/drive/folders/" + drv.root_id) if drv.root_id else None)


def loop() -> None:
    OUTBOX.mkdir(parents=True, exist_ok=True)
    SENT.mkdir(parents=True, exist_ok=True)
    drv = Drive()
    email = drv.userinfo()
    root = drv.ensure_root()
    log("uploader started account=%s root_id=%s" % (email, root))
    write_status(ok=True, account=email, root_id=root,
                 root_url="https://drive.google.com/drive/folders/" + root, last_error=None)
    while True:
        pending = list_pending()
        write_status(pending=len(pending), account=drv.account, root_id=drv.root_id,
                     root_url=("https://drive.google.com/drive/folders/" + drv.root_id) if drv.root_id else None)
        if not pending:
            time.sleep(POLL_S)
            continue
        path = pending[0]
        try:
            process_one(drv, path)
        except Exception as e:
            log("upload failed %s: %s" % (path.name, type(e).__name__))
            write_status(ok=False, last_error=type(e).__name__, last_error_jst=fmt_jst(), last_file=path.name)
            time.sleep(RETRY_S)
            continue
        # next file immediately


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        OUTBOX.mkdir(parents=True, exist_ok=True)
        SENT.mkdir(parents=True, exist_ok=True)
        drv = Drive()
        email = drv.userinfo()
        root = drv.ensure_root()
        log("once account=%s root_id=%s" % (email, root))
        write_status(ok=True, account=email, root_id=root,
                     root_url="https://drive.google.com/drive/folders/" + root)
        for path in list_pending():
            process_one(drv, path)
        sys.exit(0)
    loop()
