"""OmniVoice ONNX Runtime adapter — thay 3 forward nặng của model bằng ONNX session,
giữ nguyên generation loop gốc (tokenize, diffusion sampling, CFG, postprocess).

Dùng cho máy không có CUDA (vd AMD GPU trên Windows qua DirectML). Decoder Higgs
chứa ConvTranspose DirectML không hỗ trợ nên encoder/decoder pin CPU; chỉ LM chạy DML.
fp32-fused bắt buộc: fp16 trên DirectML sai numerics (không có fp32-accumulate).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch

log = logging.getLogger(__name__)


def _default_root() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "omnivoice_onnx"


def configure(onnx_root, pt_model_dir) -> None:
    """Point adapter at ONNX model folder + PyTorch scaffold checkpoint."""
    global LM_ONNX, AT_ENC_ONNX, AT_DEC_ONNX, PT_MODEL_DIR
    root = Path(onnx_root)
    LM_ONNX = root / "omnivoice_lm" / "model.onnx"
    AT_ENC_ONNX = root / "at_encoder" / "model.onnx"
    AT_DEC_ONNX = root / "at_decoder" / "model.onnx"
    PT_MODEL_DIR = Path(pt_model_dir)


configure(_default_root(), _default_root() / "pytorch")


def make_session(path: Path, providers: list[str], threads: int = 0) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    log.info("loading ONNX %s [%s]", path, ",".join(providers))
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


class ONNXAdapter:
    """Ba ORT session gánh phần neural net của OmniVoice.

    Encoder/decoder mặc định CPU vì DirectML không chạy được ConvTranspose của
    decoder (80070057); chúng nhỏ và chiếm ít thời gian chạy.
    """

    def __init__(self, lm_providers: list[str], at_providers: list[str] | None = None, threads: int = 0):
        at_providers = at_providers or ["CPUExecutionProvider"]
        for p in (LM_ONNX, AT_ENC_ONNX, AT_DEC_ONNX):
            if not p.exists():
                raise FileNotFoundError(f"missing ONNX model: {p}")
        self.lm = make_session(LM_ONNX, lm_providers, threads)
        self.enc = make_session(AT_ENC_ONNX, at_providers, threads)
        self.dec = make_session(AT_DEC_ONNX, at_providers, threads)

    def lm_forward(self, input_ids, audio_mask, attention_mask, position_ids=None):
        B, _, S = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(S, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0).expand(B, -1).contiguous()
            )
        feeds = {
            "input_ids": input_ids.detach().cpu().numpy().astype(np.int64),
            "audio_mask": audio_mask.detach().cpu().numpy().astype(bool),
            "attention_mask": attention_mask.detach().cpu().numpy().astype(bool),
            "position_ids": position_ids.detach().cpu().numpy().astype(np.int64),
        }
        out = self.lm.run(["logits"], feeds)[0]
        return torch.from_numpy(out).to(input_ids.device)

    def at_encode(self, audio):
        feeds = {"audio": audio.detach().cpu().numpy().astype(np.float32)}
        codes = self.enc.run(["audio_codes"], feeds)[0]
        return torch.from_numpy(codes).to(audio.device).long()

    def at_decode(self, codes):
        feeds = {"audio_codes": codes.detach().cpu().numpy().astype(np.int64)}
        wav = self.dec.run(["audio"], feeds)[0]
        return torch.from_numpy(wav).to(codes.device).float()


def patch_omnivoice_with_onnx(model, adapter: ONNXAdapter) -> None:
    """Thay OmniVoice.forward + audio_tokenizer encode/decode bằng ONNX."""
    def _onnx_forward(self, input_ids, audio_mask, labels=None, attention_mask=None,
                      document_ids=None, position_ids=None):
        if attention_mask is None:
            B, _, S = input_ids.shape
            attention_mask = torch.ones(B, 1, S, S, dtype=torch.bool, device=input_ids.device)
        elif attention_mask.dim() == 2:
            keep = attention_mask.to(torch.bool)
            attention_mask = (keep[:, None, None, :] & keep[:, None, :, None])
        elif attention_mask.dim() == 3:
            attention_mask = attention_mask.unsqueeze(1)
        logits = adapter.lm_forward(
            input_ids=input_ids, audio_mask=audio_mask,
            attention_mask=attention_mask, position_ids=position_ids,
        )
        return SimpleNamespace(logits=logits, loss=None)

    import types
    model.forward = types.MethodType(_onnx_forward, model)

    if model.audio_tokenizer is None:
        raise RuntimeError("audio_tokenizer not loaded on model")
    tok = model.audio_tokenizer

    def _onnx_encode(self, audio, *args, **kwargs):
        return SimpleNamespace(audio_codes=adapter.at_encode(audio))

    def _onnx_decode(self, audio_codes, *args, **kwargs):
        return SimpleNamespace(audio_values=adapter.at_decode(audio_codes))

    tok.encode = types.MethodType(_onnx_encode, tok)
    tok.decode = types.MethodType(_onnx_decode, tok)
    log.info("patched OmniVoice.forward + audio_tokenizer.{encode,decode} -> ONNX")


def load_pytorch_model(device: torch.device, dtype: torch.dtype = torch.float32, model_src: str | None = None):
    """Load OmniVoice đầy đủ (tokenizer + scaffold; weights không dùng để tính toán).

    model_src: đường dẫn local hoặc HF id (mặc định PT_MODEL_DIR đã configure).
    """
    src = model_src or str(PT_MODEL_DIR)
    from omnivoice.models.omnivoice import OmniVoice

    log.info("loading PyTorch OmniVoice scaffold from %s ...", src)
    t0 = time.time()
    model = OmniVoice.from_pretrained(
        src,
        device_map={"": device.type},
        dtype=dtype,
        attn_implementation="eager",
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log.info("scaffold loaded in %.1fs", time.time() - t0)
    return model
