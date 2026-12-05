"""Runs inside the runtime. usage: drive_io.py up <file> <folder_id> | down <file_id> <out> [threads]. Token in env DRIVE_TOKEN, project in QUOTA_PROJECT."""
import os, sys, time, requests, concurrent.futures as cf
H = {"Authorization": "Bearer " + os.environ["DRIVE_TOKEN"], "x-goog-user-project": os.environ.get("QUOTA_PROJECT", "")}
def up(path, folder):
    size = os.path.getsize(path)
    r = requests.post("https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable", headers={**H, "X-Upload-Content-Length": str(size)},
                      json={"name": os.path.basename(path), "parents": [folder]}); r.raise_for_status()
    url = r.headers["Location"]; CH = 256 * 1024 * 1024; off = 0
    with open(path, "rb") as f:
        while off < size:
            d = f.read(CH); end = off + len(d) - 1
            r = requests.put(url, data=d, headers={"Content-Range": f"bytes {off}-{end}/{size}"})
            if r.status_code not in (200, 201, 308): raise RuntimeError(r.text[:300])
            off += len(d)
    print("uploaded", r.json().get("id"), size)
def down(fid, out, threads=8):
    u = f"https://www.googleapis.com/drive/v3/files/{fid}"
    size = int(requests.get(u, headers=H, params={"fields": "size"}).json()["size"])
    with open(out, "wb") as f: f.truncate(size)
    CH = 64 * 1024 * 1024
    def part(s):
        e = min(s + CH, size) - 1
        for _ in range(4):
            r = requests.get(u, headers={**H, "Range": f"bytes={s}-{e}"}, params={"alt": "media"}, timeout=300)
            if r.status_code in (200, 206): break
        else: raise RuntimeError(r.text[:200])
        with open(out, "r+b") as f: f.seek(s); f.write(r.content)
    with cf.ThreadPoolExecutor(threads) as ex: list(ex.map(part, range(0, size, CH)))
    print("downloaded", size)
if __name__ == "__main__":
    t = time.time()
    (up(sys.argv[2], sys.argv[3]) if sys.argv[1] == "up" else down(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8))
    print("secs", round(time.time() - t, 1))
