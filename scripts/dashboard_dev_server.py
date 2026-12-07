"""Server dev cho dashboard: app thật + pipeline giả (chạy qua các stage, sinh field kết quả). Port 8011, key dash:s3cret."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TMP = Path(tempfile.mkdtemp(prefix="magician_dash_"))
os.environ.update({
    "DATA_DIR": str(TMP), "TTS_WARMUP": "false", "API_KEYS": "dash:s3cret",
    "ALLOW_PRIVATE_URLS": "true", "ALLOW_HTTP_URLS": "true", "VIDEO_URL_ALLOWLIST": "", "CALLBACK_URL_ALLOWLIST": "",
    "CALLBACK_SECRET": "x", "WEBHOOK_RETRY_DELAYS": "0.5", "ITEM_CONCURRENCY": "2",
    "RATE_LIMIT_PER_MINUTE": os.environ.get("RATE_LIMIT_PER_MINUTE", "60"), "PUBLIC_BASE_URL": "https://example.invalid",
})
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn  # noqa: E402

from app import errors, jobs as jobs_mod, runctx  # noqa: E402
from app.schemas import Edit  # noqa: E402

for p in errors.POLICIES.values():
    p.delays = tuple(3 for _ in p.delays)

SAMPLE = TMP / "sample.mp4"
subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x568:rate=25",
                "-t", "20", "-pix_fmt", "yuv420p", str(SAMPLE)], check=True)
STAGES = ["download", "policy", "separate", "transcribe", "ocr", "plan", "rewrite", "tts", "render", "mux", "recheck"]
STEP = float(os.environ.get("STEP", "0.6"))


def fake_process(item, res, reasons, work, out, campaign, cache):
    work.mkdir(parents=True, exist_ok=True)
    kind = item.smart_ad_id.split("_")[0]
    res.reject_reasons = [r.summary() for r in reasons]
    for st in STAGES:
        with runctx.stage(st):
            for _ in range(int(STEP / 0.05)):
                runctx.check()
                time.sleep(0.05)
            res.timings[st] = STEP
            if kind == "expired" and st == "download":
                raise errors.SourceExpired("host trả HTTP 403")
            if kind == "bad" and st == "plan":
                raise errors.InvalidInput("video dài 400s, vượt giới hạn 180s")
    res.language = "ar"
    res.edits = [Edit(segment_ids=[1], start=1.2, end=3.4, original_text="Kiếm 500$ mỗi ngày", new_text="Giải trí mỗi ngày")]
    res.policy_findings = [{"group": "misleading", "subgroup": "earning", "verdict": "fixed_in_video", "actions_applied": ["fix_audio"]}]
    res.usage = {"gpt_calls": 3, "gpt_input_tokens": 12000}
    res.compliance_check = {"passed": True, "issues": [], "passes": 1}
    res.landing_page = {"url": "javascript:alert(1)", "status": 200, "ok": True, "issues": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(SAMPLE.read_bytes())
    res.state = "partial" if kind == "partial" else "done"
    if kind == "review" and not item.reviewer_notes:
        res.compliance_check = {"passed": False, "passes": 2, "issues": [
            {"time": "00:03-00:06", "problem": "The voice-over still asserts that he is online and talking to someone else.",
             "fix_hint": "Rewrite the line to describe caller ID only."},
            {"time": "00:07", "problem": "Readable on-screen caption repeats the claim.", "fix_hint": "Replace the caption."}]}
        res.state, res.error = "needs_review", "; ".join(i["problem"] for i in res.compliance_check["issues"])
    if kind == "partial":
        res.action_required = [{"type": "landing_page", "detail": "Sửa trang đích"}]


jobs_mod.process_item = fake_process

from app.main import app  # noqa: E402

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8011, log_level="warning")
