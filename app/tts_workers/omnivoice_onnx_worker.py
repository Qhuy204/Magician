"""Worker OmniVoice ONNX (DirectML/CPU) chạy trong process riêng.

Giống hệt giao thức omnivoice_worker.py nhưng compute chạy bằng ONNX Runtime thay vì
PyTorch CUDA — dành cho máy không có NVIDIA (AMD GPU trên Windows qua DirectML, hoặc CPU).
Generation loop (CFG, diffusion sampling, postprocess) giữ nguyên của model gốc nhờ
monkey-patch, nên output tương đương engine omnivoice thường.

Giao thức JSON-lines: đọc request từ stdin, ghi response ra stdout.
  request : {"text", "language", "ref_wav": [path], "ref_text", "out", "duration"?}
  response: {"ok": true, "out", "seconds"} | {"ok": false, "error"}
"""
import argparse
import gc
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr


def send(obj: dict) -> None:
    proto.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")  # scaffold torch luôn cpu; giữ arg cho đồng nhất
    ap.add_argument("--model", default=None, help="pytorch checkpoint dir hoặc HF id (scaffold/tokenizer)")
    ap.add_argument("--onnx-dir", default=None, help="thư mục chứa omnivoice_lm/at_encoder/at_decoder")
    ap.add_argument("--provider", default="DmlExecutionProvider")
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import soundfile as sf
    import torch
    import onnxruntime as ort

    from app.omnivoice_onnx import ONNXAdapter, configure, load_pytorch_model, patch_omnivoice_with_onnx

    if args.threads:
        torch.set_num_threads(args.threads)

    avail = ort.get_available_providers()
    providers = [args.provider] if args.provider in avail else []
    if "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")
    if args.provider not in avail:
        print(f"WARN: {args.provider} không có trong {avail}, fallback CPU", file=sys.stderr)

    if args.onnx_dir:
        configure(args.onnx_dir, str(Path(args.onnx_dir) / "pytorch"))

    adapter = ONNXAdapter(providers, threads=args.threads)
    # Ưu tiên checkpoint pytorch local trong onnx-dir (đã ship/download sẵn);
    # --model HF id chỉ là fallback khi local chưa có (from_pretrained tự tải).
    from app.omnivoice_onnx import PT_MODEL_DIR
    model_src = args.model
    if args.onnx_dir and (PT_MODEL_DIR / "config.json").exists():
        model_src = str(PT_MODEL_DIR)
    model = load_pytorch_model(torch.device("cpu"), model_src=model_src)
    patch_omnivoice_with_onnx(model, adapter)
    gc.collect()
    prompts: OrderedDict = OrderedDict()
    send({"ready": True, "sampling_rate": model.sampling_rate})

    for line in sys.stdin:
        try:
            req = json.loads(line)
            ref = req["ref_wav"][0]
            key = (ref, os.path.getmtime(ref), req.get("ref_text"))
            if key not in prompts:
                prompts[key] = model.create_voice_clone_prompt(ref_audio=ref, ref_text=req.get("ref_text"))
                while len(prompts) > 32:
                    prompts.popitem(last=False)
            prompts.move_to_end(key)
            audio = model.generate(
                text=req["text"], language=req.get("language"), voice_clone_prompt=prompts[key],
                duration=req.get("duration"), num_step=args.num_step,
            )[0]
            sf.write(req["out"], audio, model.sampling_rate)
            send({"ok": True, "out": req["out"], "seconds": len(audio) / model.sampling_rate})
        except Exception as exc:  # trả lỗi về server, worker vẫn sống
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
