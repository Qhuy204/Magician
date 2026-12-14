# Magician

FastAPI service sửa voice-over của TikTok ad bị reject vì policy.

Pipeline mỗi ad (`app/pipeline.py`): download video → ffmpeg tách audio → Demucs (`htdemucs`) tách vocal/BGM →
OpenAI transcribe (`gpt-transcribe` không trả timestamp nên cắt câu theo silencedetect trên vocal stem rồi transcribe từng câu; `whisper-1` thì dùng verbose_json) → reject reason (TikTok `/smart_plus/ad/review_info/`
hoặc `reject_reasons` trong JSON) → `REWRITE_MODEL` chọn segment vi phạm và viết lại → TTS clone giọng (mặc định OmniVoice,
tuỳ chọn XTTS-v2; mẫu từ chính vocal stem) → OmniVoice `duration` / atempo cho vừa khung → ghép vào vocal stem + BGM → mux lại video (copy video stream).

## Môi trường
- Env chính (server + Demucs + OmniVoice): `D:/envs/omnivoice/python.exe` (Python 3.11, torch 2.8.0 cu128, transformers 5.24).
  Cài: torch 2.8.0 từ index cu128 rồi `pip install -r requirements.txt`.
- Env XTTS (chỉ khi `TTS_ENGINE=xtts`): `C:/Users/Qhuy/Miniconda3/envs/magician/python.exe` (torch 2.5.1 cu121, transformers<5),
  đặt `XTTS_PYTHON` trỏ vào đây. Không gộp được 2 env vì xung đột transformers.
- Ổ C: gần đầy (từng còn 198MB → lỗi "paging file too small"). Env/cache mới để trên D: (`D:/envs`, `D:/cache`);
  chạy với `HF_HOME=D:/cache/hf TEMP=D:/cache/tmp` (model OmniVoice nằm ở đó).
- ffmpeg/ffprobe phải có trong PATH. Config qua `.env` (xem `.env.example`).

## Hiệu năng / phần cứng
- `app/hardware.py`: `DEVICE=auto` tự chọn cuda (NVIDIA) / rocm (AMD, torch ROCm vẫn dùng device `cuda:N`) / mps / cpu,
  đọc VRAM free + RAM để tính số worker TTS (`tts_slots`) và `item_concurrency`. Ép tay bằng `TTS_WORKERS`, `ITEM_CONCURRENCY`.
- `app/tts.py`: mỗi worker TTS là 1 **subprocess** (`app/tts_workers/{omnivoice,xtts}_worker.py`) nói JSON-lines qua stdin/stdout,
  nên chạy được bằng Python env khác server. Nhiều instance trong 1 process bị GIL nên không nhanh hơn. Warmup lúc startup.
- OmniVoice batch không nhanh hơn (~2.2s/câu cố định trên 3060), nên 1 request/worker. Có `duration` để sinh vừa khung.
- Windows: mỗi worker OmniVoice commit ~9GB (XTTS ~4GB) dù RSS chỉ ~2GB → `hardware.host_available_gb` dùng commit
  available (GlobalMemoryStatusEx), máy này chỉ đủ 1 worker OmniVoice. Linux không bị giới hạn này.
- A/B XTTS vs OmniVoice: `data/abtest/` (prep.py, gen_*.py, eval.py, eval.json, compare/).
- `JobCache` (`app/pipeline.py`): trong 1 job, video trùng audio/transcript dùng chung kết quả separate/transcribe/rewrite/TTS.
- Đo trên RTX 3060 12GB, 10 video Arabic 15s song song: 64s (1 instance) → 47s (3 worker) → 22s (3 worker + cache).
- Docker: `Dockerfile` (build arg `TORCH_VARIANT` = cu128 | rocm6.4 | cpu; `INSTALL_XTTS=1` thêm venv XTTS), `docker-compose.yml` profile nvidia/amd/cpu.
  Mac Apple Silicon chạy native `scripts/run_mac.sh` (Docker trên Mac không có GPU).

## Sửa hình (text onscreen / pop-up / cắt)
- `app/schemas.py`: nhận format review mới (`ads`, `campaign{}`, `review_status`, `rejected_video_id`, `reasons[{category,detail,timestamps}]`)
  và format cũ (`items`, `reject_reasons: [str]`).
- `app/planner.py`: `triage` (lọc nhanh, chạy song song OCR → unfixable thì dừng, TopDrama 52s → 10s) rồi `plan_fix`
  chọn tool: fix_audio / sync_captions / replace_text / remove_text / remove_region / cut / unfixable. Guardrail: vi phạm ở
  bản chất sản phẩm (cờ bạc, app trả tiền khi xem) → unfixable, không che/né.
- `app/vision.py`: EasyOCR 2fps → text track (gộp box cùng vị trí + nội dung; frame tĩnh dùng lại kết quả OCR).
- `app/video_edit.py`: remove_region = alpha blending 2 video full-frame (`CoverLayer` Ken Burns từ meme trong `app/assets/overlays/*.jpg|png`, random mỗi render; `out = alpha*B + (1-alpha)*A`, alpha mặc định `settings.cover_alpha`=0.5, planner override per-action, ramp 0.35s 2 đầu) — chỉ cho nội dung 18+/gore; caption xoá/thay vẫn blur strip nhỏ; footage app/watermark/logo kệ;
  text mới vẽ bằng ffmpeg drawtext (PIL trên Windows không có raqm nên không nối chữ Arab được);
  màu chữ đoán bằng diff với frame sạch + k-means. Video > `MAX_VIDEO_SECONDS` (180s) bị từ chối ngay sau download.
- `pip install easyocr` kéo torch PyPI ghi đè bản CUDA → luôn cài lại torch/torchvision từ index cu128 sau đó.
- Test: `data/test/visual/run_item.py <ad.json> <video.mp4> <tag>` (ad_synth*.json + synthetic*.mp4 tự tạo; ad_arabic3.json = TopDrama → unfixable).

## Backend: queue / retry / cancel (`app/jobs.py`, `app/store.py`, `app/errors.py`, `app/runctx.py`)
- State trong RAM, ghi xuống SQLite `data/magician.db` (jobs + request gốc, events, webhook outbox) mỗi lần đổi.
  Start lại: item `running` → `pending` (event `resumed`), webhook pending gửi tiếp. `data/jobs/*/job.json` cũ import 1 lần.
- Scheduler cấp item, toàn server tối đa `item_concurrency`, xoay vòng theo client. Item chạy trong thread (`asyncio.to_thread`)
  với `RunContext` (contextvar): stage hiện tại, timeout từng stage (`STAGE_TIMEOUTS`), kill. Subprocess phải chạy qua
  `runctx.run` / `runctx.tracked` để kill được; vòng lặp dài gọi `runctx.check()`. Thread con (ThreadPoolExecutor) KHÔNG
  thừa kế contextvar.
- Pipeline lưu kết quả từng bước vào work dir (`source.mp4`, `vocals.wav`/`bgm.wav`, `transcript.json`, `tracks.pkl`,
  `triage.json`, `plan_raw.json`, `rewrite.json`, `tts_*.wav`; ghi `.part` rồi rename) → retry/resume không gọi lại OpenAI.
  Pipeline chạy trên bản copy `ItemResult`, `jobs.py` copy `RESULT_FIELDS` về khi xong.
- `errors.classify` → `error_code` + `POLICIES` (số lần + delay). `source_expired` không tự retry, cần `/retry` + `video_urls`.
- Webhook outbox: `item.done` + `job.done`, cùng job gửi tuần tự theo rowid, retry `WEBHOOK_RETRY_DELAYS`.
- Dedup: cùng client + smart_ad_id + video + reasons với item chưa xong → trả job cũ; `Idempotency-Key` header.
- Cleanup mỗi giờ (`WORK_RETENTION_HOURS`, `OUTPUT_RETENTION_DAYS`, `JOB_RETENTION_DAYS`); ổ < `MIN_FREE_GB` → pause + 503.

## Lệnh
- Service (Task Scheduler, supervisor `scripts/run_service.ps1` tự restart sau 5s):
  `powershell -ExecutionPolicy Bypass -File scripts/service.ps1 install|status|restart|stop|start|logs|uninstall [-Only api|tunnel]`.
  Đã cài trên máy này (task `Magician-API`, `Magician-Tunnel`, chạy khi user đăng nhập). Sửa code xong: `service.ps1 restart -Only api`.
- Chạy tay: `HF_HOME=D:/cache/hf D:/envs/omnivoice/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --proxy-headers`
  (dừng task api trước, không thì trùng port).
- Kiểm tra compile: `D:/envs/omnivoice/python.exe -m compileall -q app`
- Test backend (pipeline giả, không GPU/OpenAI, ~20s): `D:/envs/omnivoice/python.exe -m pytest tests -q`
- E2E pipeline thật trên instance test port 8010: xem docstring `tests/e2e_real.py` (full / cancel / expired / resume).
  Máy này chỉ đủ commit RAM cho 1 worker OmniVoice → phải dừng service api trước khi chạy instance test.
- Log: `data/logs/magician.log` (có `[job/ad]`), `api.err.log`, `tunnel.err.log`, `supervisor.log`.
- Git: https://github.com/Qhuy204/Magician.git (`data/`, `.env` bị ignore).
- Shell heredoc dài (>~150 dòng) bị cắt → ghi script ra file bằng tool write rồi chạy.

## Lỗi đã gặp
- ffmpeg đọc lệnh từ stdin: khi stdin là pipe không có EOF (pytest, 1 số môi trường service) process ffmpeg TREO dù
  input là file. Mọi lệnh ffmpeg phải có `-nostdin`. Render qua pipe (video_edit.render) mà exception giữa chừng thì
  decoder vẫn ghi vào pipe không ai đọc → wait() treo vĩnh viễn: phải wait(timeout) rồi kill.

## API
- `POST /jobs?callback_url=...` (+ header `Idempotency-Key`) body = JSON review (format cũ `items` hoặc mới `ads`). 202 + `job_id`.
- `GET /jobs`, `GET /jobs/{id}` (progress, queue_position, item stage/attempt/error_code/retryable/next_retry_at),
  `GET /jobs/{id}/events`, `POST /jobs/{id}/retry`, `POST /jobs/{id}/cancel` (kill), `GET /jobs/{id}/webhooks`,
  `POST /jobs/{id}/webhooks/resend`, `GET /ready` (public), `GET /status`, `GET /metrics` (localhost không cần ký).
- `GET /files/{job_id}/{smart_ad_id}.mp4?exp=&sig=`: video kết quả.
- Webhook: `item.done` / `job.done`, headers `X-Magician-Event`, `X-Magician-Event-Id`, `X-Magician-Signature` =
  `sha256=HMAC(CALLBACK_SECRET, "{ts}.{body}")`. Spec đầy đủ: README mục 4–5.

## Public (Cloudflare Tunnel)
- Domain: https://magician.qhuy204.id.vn → tunnel `magician` (id 66ed9ef9-1d4e-420d-8f9d-054d79d43336) → http://localhost:8000
- Config riêng: `C:\Users\Qhuy\.cloudflared\magician.yml` (KHÔNG dùng `config.yml` mặc định, file đó của tunnel `hoanganh`;
  lệnh `tunnel route dns` không có `--config` sẽ trỏ nhầm DNS sang tunnel đó).
- Chạy tay: `"C:\Program Files (x86)\cloudflared\cloudflared.exe" --config C:\Users\Qhuy\.cloudflared\magician.yml tunnel run`
- Server bind 127.0.0.1. Tunnel + server chạy bằng Task Scheduler (xem Lệnh).

## Bảo mật (`app/security.py`, middleware trong `app/main.py`)
- Client: `API_KEYS=client_id:secret,...`. Mặc định bắt buộc ký HMAC: headers X-Client-Id/X-Timestamp/X-Nonce/X-Signature,
  string_to_sign = ts\nnonce\nMETHOD\npath?query\nsha256(body). Client mẫu: `clients/magician_client.py`, `clients/magician-client.mjs`.
- SSRF: `check_public_url` cho video_url (cả từng hop redirect) và callback_url; allowlist qua `VIDEO_URL_ALLOWLIST`.
  Test local với URL localhost phải đặt `ALLOW_PRIVATE_URLS=true` + `ALLOW_HTTP_URLS=true` + `VIDEO_URL_ALLOWLIST=`.
- `/files` cần `?exp=&sig=` (FILE_SIGNING_KEY). Mọi response `Cache-Control: private, no-store` (Cloudflare từng cache mp4 4h).
- Test bảo mật end-to-end: `python data/test/security_test.py` (30 case, chạy qua domain public).
- Docs đầy đủ cho người dùng API: `README.md`.

## Dashboard web (`/ui`)
- `app/static/dashboard.html`: single-file HTML+JS, serve ở `/` và `/ui` (public — shell tĩnh không chứa secret).
- Browser ký HMAC bằng WebCrypto (sha256hex + HMAC-SHA256 hex, nonce 16 byte random). Secret lưu localStorage `mg_cid`/`mg_secret`.
- Chữ ký phải khớp `security.body_signature` — test khớp bằng `D:/cache/tmp/sigtest.mjs` vs Python.
- `crypto.getRandomValues` bắt buộc TypedArray, KHÔNG truyền ArrayBuffer (browser throw, harness Node bắt được).
- Test render bằng harness DOM shim: `D:/cache/tmp/domtest.mjs` (render paths) + `domtest2.mjs` (deep render mọi item/job thật).
- `GET /jobs` list entry KHÔNG có `items` — chỉ có `progress{total,finished,<state>}`; item đầy đủ ở `GET /jobs/{id}`.
- Event ts là epoch float (không phải ISO), kind/message/data/smart_ad_id.
- Harness render test giữ trong repo: `node scripts/dashboard_test.mjs` (cần service đang chạy + .env có API_KEYS).
- Giao diện theo style Ads Check V8 (khung xanh đậm + rail icon trái + bảng job sáng + panel chi tiết bên phải, font Google Sans Flex). Tự viết lại bằng HTML/CSS, không copy bundle/asset của SMIT.
- Detail vẽ lại tại chỗ (`setHtml` so sánh HTML, card item theo key) — KHÔNG innerHTML cả detail mỗi lần poll, nếu không `<video>` đang phát bị reset. Link `/files` ký lại mỗi GET → cache theo path (`videoSrc`), dùng path tương đối.
- Poll tiết kiệm rate limit (chung `RATE_LIMIT_PER_MINUTE` với client tích hợp): `/status` 15s, detail chỉ khi job còn chạy/đổi progress, events incremental `after=`.
- Job `state=done` kể cả khi item lỗi hết → dashboard hiển thị theo `jobState()` (failed / done_issues).
- Đồng hồ máy lệch: sync offset từ header `Date` của `/ready`, 401 "timestamp" tự retry 1 lần. Chỉ logout khi 401 invalid credentials.
- Favicon phải inline (data URI): `/favicon.ico` không public → 401 → tính vào giới hạn 10 lần sai/phút/IP.
- Duyệt tay: `POST /jobs/{id}/items/{aid}/review` (`jobs.review`). approve: needs_review → done/partial + gửi lại
  item.done; revise: note cộng dồn vào `AdItem.reviewer_notes` (lưu trong request) rồi `retry(force)`. Lịch sử ở
  `ItemResult.reviews`. Dashboard: tab/rail "Cần duyệt", panel duyệt trong item.
- Pipeline feedback: `reviewer_notes` → planner (`reviewer_notes`, PLAN_PROMPT_VERSION 5) + rewrite; issues recheck
  lượt 1 → cả planner lượt 2 lẫn rewrite (trước đây rewrite không thấy feedback nên lượt 2 không sửa được lỗi
  voice-over). Cache rewrite giờ là `rewrite_v3.json`. Retry xoá cache theo pattern `plan*_raw.json`, `rewrite*.json`
  (trước đây xoá nhầm tên cũ nên force-retry dùng lại plan/rewrite cũ).
- Recheck: dải blur trên caption đã xoá/thay là cách xử lý chủ đích, không flag "hidden with blur".
- `REQUIRE_REVIEW=true` (`config.require_review`): mọi item render xong dừng ở `needs_review`
  (`error="đạt recheck — chờ duyệt thủ công"`), client chỉ thay ad sau approve. `AIGC_OVERLAY` mặc định
  `false` (không burn nhãn "AI-generated voice" lên video); `action_required: aigc_label` vẫn có trong
  kết quả item để client biết phải bật nhãn AIGC trên TikTok.
- E2E thật trên Chrome headless: `python scripts/dashboard_dev_server.py` (port 8011, pipeline giả, key dash:s3cret) rồi `node scripts/dashboard_e2e.mjs` (~40 case, gồm duyệt approve/revise). Harness: `BASE=http://127.0.0.1:8011 API_KEY=dash:s3cret node scripts/dashboard_test.mjs`.

## Quyết định thiết kế hiện tại (11/2026, theo yêu cầu user)
- **Service không phán xét sản phẩm**: kể cả ngành bị cấm cũng sửa text+sound. Không còn triage, không còn decision `unfixable`.
- **Alpha blending thay cắt/blur**: video giữ nguyên độ dài; remove_region blend video meme full-frame trong đoạn 18+ (cut do model hallucinate cũng thành remove_region trong `_validate`). Planner chỉ cover nội dung 18+/gore — footage app, watermark, logo giữ nguyên kể cả khi mô tả chức năng giả (quyết định vận hành của user).
- Cache plan/rewrite theo phiên bản prompt: `plan_v{N}_raw.json` (`PLAN_PROMPT_VERSION` trong planner.py), `rewrite_v2.json` — đổi prompt phải tăng version nếu không retry vẫn dùng kết quả cũ.
- `blur()` vùng lớn phải downscale xuống ~200px trước khi GaussianBlur (kernel tỉ lệ vùng — full-frame k=321 tốn 291ms/frame, downscale còn ~1ms).
- TTS mỗi câu có thể synth 2-3 lần (raw0 → shorten/lengthen LLM → raw1 → fill). Pass `fill` chỉ chạy khi câu < FILL_BELOW (0.7) khung — đệm kín khung tốn ~3s/câu không đáng.
- `/status` có `live` (cpu/ram/gpu util), cache 4s — dashboard hiển thị meter. GPU stats qua pynvml (nvidia-ml-py), fallback nvidia-smi.
- CDN TikTok (VN) drop SYN ngẫu nhiên theo IP (~30% connect timeout): `media.download` retry nhanh trong hàm
  (`download_attempts`=4, connect timeout 8s thay vì 30s), scheduler retry chỉ là lớp cuối. Mỗi lần connect là
  independent nên 4 lần đủ chặn hầu hết flake.
- ROCm Docker: KHÔNG dùng `group_add` trong compose — group `render` không tồn tại trong base image (crash
  "unable to find group render") và GID host khác nhau tùy máy. `docker-entrypoint.sh` start as root, đọc GID thật
  của /dev/kfd + /dev/dri/renderD*, tạo group đúng GID cho user magician, rồi drop privileges bằng runuser.

## OmniVoice ONNX + DirectML (cho máy AMD Windows, 30/11/2026)
- Repo export đúng: `D:\cache\omnivoice-onnx-afun9` (AFun9/Omnivoice-onnx) — monkey-patch giữ nguyên generation loop production, thay 3 forward bằng ONNX. Repo onnx-community trên HF SAI (loop simplified thiếu CFG → output noise).
- Export: `export_audio_tokenizer.py` + `export_lm.py` (đã patch `_common.py` PT_MODEL_DIR trỏ vào HF snapshot). onnxsim chết với model >2GB (bỏ qua được); ORT optimizer SEGFAULT ở opt_level=99 nhưng chạy ở opt_level=2 (fusion 7087→3168 nodes) — xem `opt_both.py`. fp16 conversion của onnxconverter_common lỗi type mismatch trong RMSNorm — dùng `opt_model.convert_float_to_float16()` của ORT thì convert được NHƯNG fp16 trên DirectML ra noise (DML không fp32-accumulate như CUDA tensor core) → **chỉ dùng fp32-fused** (`output/omnivoice_lm_fused32`).
- DirectML KHÔNG chạy được Higgs decoder (ConvTranspose → 80070057): decoder (và encoder) pin CPU, chỉ LM chạy DML. Decoder fp32 82MB nhỏ, không đáng kể.
- Trộn session DML+CPU trong onnx-community từng segfault — với export AFun9 chưa gặp lại.
- Kết quả RTX 3060: RTF 0.7-2.2 tuỳ tải máy ở num_step=8 (32 step: ~2.7), chất lượng ngang production (sim ar 0.72/es 0.82, CER ar 1.1%). num_step=8 giữ chất lượng ngang 32 — cân nhắc giảm cho cả production CUDA.
- DirectML là Windows API: Docker/KHÔNG thể chuyển nó vào container — máy AMD Windows bắt buộc chạy native.
- Bundle test cho máy AMD: `F:\magician-omnivoice-dml-test.zip` (source `D:\cache\dml-bundle`): setup.ps1 1 lệnh cài hết + test. Đã validate end-to-end trên máy này với python 3.13 venv sạch.
- PowerShell .ps1 trên Windows PowerShell 5.1: file UTF-8 không BOM bị đọc theo ANSI → ký tự non-ASCII (em-dash, tiếng Việt có dấu) phá vỡ parser với lỗi rất khó hiểu. Fix: strip non-ASCII + ghi BOM (`\xef\xbb\xbf`). KHÔNG nhúng python vào ps1 bằng here-string — tách thành file .py riêng.
