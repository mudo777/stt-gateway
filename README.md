# stt-gateway

A self-hosted, OpenAI-compatible speech-to-text gateway that rents a GPU **only when you need it**: it creates a Google Colab L4 runtime on demand, runs a Japanese ASR model with word timestamps and speaker diarization on it, and tears the runtime down when it has been idle.

> Personal project, published as-is. **No warranty, no support.** It relies on Colab's MCP/API surface (which is unofficial and may change or break at any time) and on **your own Colab subscription / compute units**. Make sure your use complies with Google's and Colab's terms of service.

日本語の要約は末尾にあります / Japanese summary at the bottom.

## Architecture

```
Auday (iPhone) --Tailscale--> stt-gateway (:8090, API-key auth, /v1/audio/transcriptions)
                                   |  Colab API: create L4 runtime on demand, push runtime_server.py
                                   v
                         Colab L4 runtime  (joins the tailnet as a tag:colab node)
                           runtime_server.py : CohereLabs/cohere-transcribe-2.0 (2B) ASR, word timestamps
                           diar_worker.py    : diarization with nvidia/Nemotron-3-Diarization
```

- **Transport (primary):** the runtime installs Tailscale in userspace-networking mode, joins your tailnet as a `tag:colab` node, and the gateway POSTs audio straight to it.
- **Transport (fallback):** if the tailnet path is unavailable, audio is streamed as base64 chunks through Colab's `execute_code` tool.
- **Idle shutdown:** after 10 minutes without requests (`STT_IDLE_TIMEOUT=600`) the runtime is deleted.
- **No GPU available:** Colab's `Precondition check failed` (no L4 free) is retried at 15 / 30 / 60 s intervals, up to 300 s in total.
- **Async jobs:** the Auday app submits a job and polls `POST /jobs/{id}/status` / `GET /jobs/{id}/result` (also under `/v1/jobs` and `/v1/audio/transcriptions/jobs`). Finished results are written to `outbox/`.
- **Drive archive:** `drive-upload/upload_drive.py` (`stt-drive-upload`) watches the outbox and saves each result JSON to Google Drive in `YYYY/MM/DD` folders based on the recording date in **JST**.
- **ASR model:** `CohereLabs/cohere-transcribe-2.0` (2B), run through a pinned `transformers` commit, with the language set to `language="ja"` and `transcript_mode="clean"` by default (`ASR_TRANSCRIPT_MODE`). It replaced `dena-ai/Haas-ja-v1.0-dialogue` on 2026-12-11.
  - The model is loaded from the local snapshot directory, not by repo id + revision. Loading by repo id silently falls back to the wrong `alignment_tokenizer` (root vocab), and word timestamps then fail with a CTC dimension error. Loading checks that the alignment tokenizer was picked up.
  - Speech-aligned VAD chunking: audio is pre-split with offline `silero-vad` into `<=28 s` speech chunks (`ASR_MAX_CHUNK_S`) so non-speech/silence is skipped and cuts land on natural pauses instead of the processor's 35 s energy splitter.
  - Repetition-loop guard: each chunk gets a per-chunk `max_new_tokens` budget scaled to its own duration (`ASR_TOK_PER_S`, default 35 per second). A chunk whose output hits its budget, has a high windowed compression ratio (`ASR_REP_CR`, default 2.6), or contains an inline repetition run is re-decoded with beam search (`num_beams=4`) plus gentle `repetition_penalty` / `no_repeat_ngram_size`. Remaining inline/tail loops (even with trailing punctuation or partial final copies) are trimmed; a chunk that still loops is split at an interior 250 ms quiet window and retried once before being dropped (`ASR_DROP_CR`, default 3.2).
  - Timestamps & segmentation: word alignment runs per chunk with bounded re-sync so one symbol mismatch cannot cascade-skip later pieces, and speaker transitions are snapped to nearby pauses/punctuation (`ASR_SPK_SNAP_S`, default 0.4 s) to avoid mid-word splits.
  - The model is loaded with the literal call `load_model("CohereLabs/cohere-transcribe-2.0")`, so `stt-status` picks up and displays the model name automatically.
- **Status page:** `status/status.py` (`stt-status`, port 8001) reads the gateway's `/health` and shows state, remaining runtime time, compute units, and VRAM / GPU utilization. It is read-only, except for an optional "pre-warm" button.

## Layout

```
gateway/gateway.py          OpenAI-compatible API, Colab lifecycle, async jobs
runtime/runtime_server.py   ASR server pushed to the Colab runtime
runtime/diar_worker.py      diarization worker (Nemotron-3-Diarization)
runtime/drive_io.py         Drive up/down helper used inside the runtime
status/status.py            read-only status page
drive-upload/upload_drive.py  outbox -> Google Drive uploader
deploy/systemd/             generic systemd unit samples
.env.example                all configuration variables with placeholders
```

## Setup

Requirements: Linux host with Python 3.12+ and Tailscale; a Colab plan with L4 access; a Google Cloud project; a Tailscale tailnet.

1. **Install**
   ```bash
   sudo useradd -r -m -d /opt/stt-gateway stt
   sudo -u stt git clone <this repo> /opt/stt-gateway
   cd /opt/stt-gateway && sudo -u stt python3 -m venv venv
   sudo -u stt venv/bin/pip install fastapi uvicorn requests google-auth google-auth-oauthlib python-multipart
   sudo -u stt mkdir -p data && sudo chmod 700 data
   ```
2. **Configure.** `cp .env.example /etc/stt-gateway.env`, `chmod 600` it, and edit. At minimum set `STT_API_KEY`, `COLAB_QUOTA_PROJECT` (your GCP project ID), `STT_BIND` (e.g. your Tailscale IP) and `STT_GATEWAY_HOME`.
3. **Colab credentials.** Put OAuth user credentials for the Colab API (`authorized_user` JSON, with a refresh token) at `$STT_GATEWAY_HOME/colab_oauth.json`. The gateway uses the Colab MCP/API with your account, so your Colab subscription's compute units are consumed.
4. **Tailscale (recommended).** Define `tag:colab` in your tailnet ACL (`tagOwners`), let the gateway host reach it on port 9000, create an auth key that can apply that tag and save it as `$STT_GATEWAY_HOME/ts_colab_authkey`. Without this file the gateway falls back to the `execute_code` transport (slower). Tag and hostname prefix are configurable via `STT_TS_TAG` / `STT_TS_HOST_PREFIX`.
5. **Drive upload (optional).** Create a Drive-scoped OAuth credential, save it to `STT_DRIVE_OAUTH`, then enable `stt-drive-upload`. For the status page's compute-unit display, save a *separate* Colab OAuth copy to `STT_STATUS_COLAB_OAUTH`.
6. **Run**
   ```bash
   sudo cp deploy/systemd/*.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now stt-gateway stt-status stt-drive-upload
   ```
7. **Try it**
   ```bash
   curl -H "Authorization: Bearer $STT_API_KEY" \
        -F file=@sample.m4a -F model=whisper-1 \
        http://<gateway-host>:8090/v1/audio/transcriptions
   ```
   The first request spends a few minutes creating and warming the runtime; later requests are fast until the idle timeout.

Never commit `api_key`, `ts_colab_authkey`, `*oauth*.json`, `runtime_state.json`, or anything under `jobs/`, `outbox/`, `sent/`, `logs/` (see `.gitignore`). Recordings and transcripts are private data.

## Notes

- The ASR model (`CohereLabs/cohere-transcribe-2.0`), `transformers`, and the diarization model (`nvidia/Nemotron-3-Diarization`) are third-party; check their licenses.
- The hallucination post-filter ships with a tiny default list; add your own fragments via `STT_HALLU_LEX`.
- Tested only in the author's setup. Expect to read the code.

## License

MIT, see [LICENSE](LICENSE).

---

## 日本語の要約

Auday（iPhone）などから使える、OpenAI互換の自前文字起こしサーバーです。リクエストが来たときだけ Colab の L4 ランタイムを作り、日本語ASR（Cohere Transcribe 2.0（2B）、単語単位のタイムスタンプ）と話者分離（Nemotron-3-Diarization）を動かし、10分使われなければランタイムを削除します。ランタイムは Tailscale の `tag:colab` ノードとして参加し、ゲートウェイが音声を直接送ります（だめな場合は `execute_code` でbase64送信）。L4が空いていないときは15/30/60秒間隔で最大300秒リトライします。結果は非同期ジョブで返し、`outbox` に書いたJSONを `stt-drive-upload` が録音日（JST）の `年/月/日` フォルダで Google Drive に保存します。`stt-status`（:8001）は状態・残り時間・コンピュートユニット・VRAM/GPU使用率を表示します。

Colab の非公式なMCP/APIと、自分自身の Colab 契約に依存する個人プロジェクトで、無保証・サポートなしです。セットアップ手順は上の Setup を参照してください。
