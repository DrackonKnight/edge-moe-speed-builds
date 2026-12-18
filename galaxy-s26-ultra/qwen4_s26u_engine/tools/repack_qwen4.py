#!/usr/bin/env python3
"""Zero-pip streaming shard-by-shard repacker for Qwen4-35B-A3B -> Galaxy S26 Ultra.

Reads Hugging Face safetensors directly (pure Python header parser + libquant_helper.dylib)
from either a local checkpoint directory (`--source-dir`) or Hugging Face Hub (`--hf-repo`,
streaming one shard at a time and deleting each temp shard immediately).

Outputs:
  - qwen4_s26u.bin     (resident dense/attn/shared + O_DIRECT embed + routed experts pool)
  - engram_int4.bin    (4KB-aligned Layer-1 PLE n-gram table for O_DIRECT UFS reads)
  - tokenizer.qw4      (compact byte/BPE + special-token table if tiktoken.model present)
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DTYPE_MAP = {
    "fp16": 0,
    "q4_g64": 1,
    "q4_g128": 2,
    "q2_g128": 3,
    "q1_g64": 4,
    "f32": 5,
}
DTYPE_ELEM_BYTES = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "I64": 8, "I32": 4}

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int = 0, seed: int = 1234) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    out = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        out.append(2 * (_splitmix64(value) % half_bound) + 1)
    return out


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def row_bytes(dtype_id: int, cols: int) -> int:
    if dtype_id == 0:
        return cols * 2
    if dtype_id == 1:
        return ((cols + 63) // 64) * 36
    if dtype_id == 2:
        return ((cols + 127) // 128) * 68
    if dtype_id == 3:
        return ((cols + 127) // 128) * 36
    if dtype_id == 4:
        return ((cols + 63) // 64) * 10
    if dtype_id == 5:
        return cols * 4
    raise ValueError(f"Unknown dtype {dtype_id}")


class QuantLib:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        self.lib.qh_bf16_to_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.qh_fp16_to_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        self.lib.qh_fp8_block128_to_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p
        ]
        self.lib.qh_fp8_scalar_to_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_float, ctypes.c_size_t, ctypes.c_void_p
        ]
        self.lib.qh_pack_rows_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p
        ]

    def decode_fp8_scalar_to_f32(self, raw: bytes, scale: float) -> bytearray:
        n = len(raw)
        out = bytearray(n * 4)
        out_buf = (ctypes.c_char * (n * 4)).from_buffer(out)
        in_buf = (ctypes.c_char * n).from_buffer_copy(raw)
        self.lib.qh_fp8_scalar_to_f32(in_buf, ctypes.c_float(scale), n, out_buf)
        return out

    def decode_to_f32(self, raw: bytes, st_dtype: str, shape: list[int], scale_raw: bytes | None = None) -> bytearray:
        n = 1
        for d in shape:
            n *= d
        out = bytearray(n * 4)
        out_buf = (ctypes.c_char * (n * 4)).from_buffer(out)
        if st_dtype == "F32":
            out[:] = raw
            return out
        in_buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
        if st_dtype == "BF16":
            self.lib.qh_bf16_to_f32(in_buf, n, out_buf)
        elif st_dtype == "F16":
            self.lib.qh_fp16_to_f32(in_buf, n, out_buf)
        elif st_dtype == "F8_E4M3":
            assert scale_raw is not None
            rows = 1
            for d in shape[:-1]:
                rows *= d
            cols = shape[-1]
            sc_buf = (ctypes.c_char * len(scale_raw)).from_buffer_copy(scale_raw)
            self.lib.qh_fp8_block128_to_f32(in_buf, sc_buf, rows, cols, out_buf)
        else:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype}")
        return out

    def pack_rows(self, f32_buf: bytearray, rows: int, cols: int, dtype_id: int) -> bytes:
        rb = row_bytes(dtype_id, cols)
        out = (ctypes.c_uint8 * (rows * rb))()
        in_buf = (ctypes.c_char * len(f32_buf)).from_buffer(f32_buf)
        self.lib.qh_pack_rows_f32(in_buf, rows, cols, dtype_id, out)
        return bytes(out)


def read_safetensors_header(f):
    f.seek(0)
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def normalize_tensor_name(raw_name: str) -> str | None:
    if raw_name.startswith("model.visual."):
        return None
    n = raw_name
    if n.startswith("model.language_model."):
        n = n[len("model.language_model."):]
    if n == "embed_tokens.weight":
        return "embed_tokens"
    if n == "lm_head.weight":
        return "lm_head"
    return n


def classify_target_dtype(norm_name: str, shape: list[int], other_dtype: int) -> int:
    # Keep 1D vectors (norms, A_log, dt_bias), routers, conv1d, and hyper_connections high-precision FP16
    if len(shape) == 1:
        return DTYPE_MAP["fp16"]
    if any(k in norm_name for k in [
        "hyper_connection", "conv1d", "mlp.gate.weight", "shared_expert_gate.weight",
        "norm", "A_log", "dt_bias"
    ]):
        return DTYPE_MAP["fp16"]
    return other_dtype


def pack_tokenizer(tok_dir_or_files: dict[str, bytes], out_path: str, eos_id: int, bos_id: int):
    tik_raw = tok_dir_or_files.get("tiktoken.model")
    cfg_raw = tok_dir_or_files.get("tokenizer_config.json")
    if not tik_raw:
        return False

    entries = []
    for line in tik_raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        b64, idx_s = line.split()
        entries.append((int(idx_s), base64.b64decode(b64)))

    specials = []
    im_start_id = -1
    im_end_id = eos_id
    think_o = -1
    think_c = -1
    vocab_size = len(entries)
    if cfg_raw:
        cfg = json.loads(cfg_raw.decode("utf-8"))
        at = cfg.get("added_tokens_decoder", {})
        for k, v in sorted(at.items(), key=lambda x: int(x[0])):
            tid = int(k)
            txt = v.get("content", "")
            vocab_size = max(vocab_size, tid + 1)
            if "reserved" in txt:
                continue
            specials.append((tid, txt.encode("utf-8")))
            if txt == "<|im_start|>":
                im_start_id = tid
            elif txt == "<|im_end|>":
                im_end_id = tid
            elif txt == "<think>":
                think_o = tid
            elif txt == "</think>":
                think_c = tid

    with open(out_path, "wb") as f:
        f.write(b"QW4TOK1\x00")
        f.write(struct.pack("<IIIiiiiii", vocab_size, len(entries), len(specials),
                            bos_id, eos_id, im_start_id, im_end_id, think_o, think_c))
        for tid, bs in entries:
            f.write(struct.pack("<IH", tid, len(bs)))
            f.write(bs)
        for tid, bs in specials:
            f.write(struct.pack("<IH", tid, len(bs)))
            f.write(bs)
    return True


def main():
    ap = argparse.ArgumentParser(description="Repack Qwen4-35B-A3B checkpoint for S26 Ultra")
    ap.add_argument("--source-dir", help="Local safetensors checkpoint directory")
    ap.add_argument("--hf-repo", help="HuggingFace repo id (e.g. Qwen/Qwen4-35B-A3B-FP8)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--routed-quant", default="q1_g64", choices=["q1_g64", "q2_g128", "q4_g64", "fp16"])
    ap.add_argument("--other-quant", default="q4_g64", choices=["q4_g64", "fp16"])
    ap.add_argument("--engram-quant", default="q4_g128", choices=["q4_g128", "q4_g64", "fp16"])
    ap.add_argument("--embed-odirect", type=int, default=1, help="1=stream embed_tokens from UFS via O_DIRECT")
    args = ap.parse_args()

    if not args.source_dir and not args.hf_repo:
        ap.error("Provide --source-dir or --hf-repo")

    os.makedirs(args.out_dir, exist_ok=True)
    qlib_path = os.path.join(ROOT_DIR, "build", "macos", "libquant_helper.dylib")
    if not os.path.exists(qlib_path):
        raise FileNotFoundError(f"Missing {qlib_path}; compile tools/quant_helper.c first")
    qlib = QuantLib(qlib_path)

    def _make_req(url: str, extra_headers: dict[str, str] | None = None) -> urllib.request.Request:
        headers = dict(extra_headers or {})
        hf_tok = os.environ.get("HF_TOKEN", "").strip()
        if hf_tok:
            headers["Authorization"] = f"Bearer {hf_tok}"
        return urllib.request.Request(url, headers=headers)

    def fetch_meta(rel_path: str) -> bytes:
        if args.source_dir:
            return open(os.path.join(args.source_dir, rel_path), "rb").read()
        url = f"https://huggingface.co/{args.hf_repo}/resolve/main/{rel_path}"
        with urllib.request.urlopen(_make_req(url)) as resp:
            return resp.read()

    def read_remote_scalar_tensor(shard_rel: str, tensor_key: str) -> float:
        url = f"https://huggingface.co/{args.hf_repo}/resolve/main/{shard_rel}"
        with urllib.request.urlopen(_make_req(url, {"Range": "bytes=0-131071"})) as resp:
            buf = resp.read()
        hdr_len = struct.unpack("<Q", buf[:8])[0]
        if 8 + hdr_len > len(buf):
            with urllib.request.urlopen(_make_req(url, {"Range": f"bytes=0-{8 + hdr_len - 1}"})) as resp:
                buf = resp.read()
        st_hdr = json.loads(buf[8:8 + hdr_len].decode("utf-8"))
        meta = st_hdr[tensor_key]
        o0, o1 = meta["data_offsets"]
        data_base = 8 + hdr_len
        with urllib.request.urlopen(_make_req(url, {"Range": f"bytes={data_base + o0}-{data_base + o1 - 1}"})) as resp:
            raw = resp.read()
        dt = meta["dtype"]
        if dt == "BF16":
            return struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw)[0] << 16))[0]
        if dt == "F32":
            return struct.unpack("<f", raw)[0]
        if dt == "F16":
            f32_bytes = qlib.decode_to_f32(raw, "F16", [1])
            return struct.unpack("<f", f32_bytes)[0]
        raise ValueError(f"Unsupported scalar dtype {dt} for {tensor_key}")

    def read_local_scalar_tensor(shard_path: str, tensor_key: str) -> float:
        with open(shard_path, "rb") as sf:
            data_base, st_hdr = read_safetensors_header(sf)
            meta = st_hdr[tensor_key]
            o0, o1 = meta["data_offsets"]
            sf.seek(data_base + o0)
            raw = sf.read(o1 - o0)
        dt = meta["dtype"]
        if dt == "BF16":
            return struct.unpack("<f", struct.pack("<I", struct.unpack("<H", raw)[0] << 16))[0]
        if dt == "F32":
            return struct.unpack("<f", raw)[0]
        if dt == "F16":
            f32_bytes = qlib.decode_to_f32(raw, "F16", [1])
            return struct.unpack("<f", f32_bytes)[0]
        raise ValueError(f"Unsupported scalar dtype {dt} for {tensor_key}")

    raw_cfg = json.loads(fetch_meta("config.json").decode("utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)
    idx_json = json.loads(fetch_meta("model.safetensors.index.json").decode("utf-8"))
    weight_map: dict[str, str] = idx_json["weight_map"]

    # Extract architecture parameters
    vocab_size = tc["vocab_size"]
    H = tc["hidden_size"]
    L = tc["num_hidden_layers"]
    full_int = tc.get("full_attention_interval", 4)
    nh = tc["num_attention_heads"]
    nkv = tc["num_key_value_heads"]
    hd = tc.get("head_dim", H // nh)
    partial_rotary = tc.get("partial_rotary_factor", 1.0)
    rope_theta = tc.get("rope_parameters", {}).get("rope_theta", tc.get("rope_theta", 10000000.0))
    hc_count = tc.get("hc_count", 4)
    hc_lowrank = tc.get("hc_lowrank", 256)
    E = tc["num_experts"]
    topk = tc["num_experts_per_tok"]
    norm_topk = 1 if tc.get("norm_topk_prob", True) else 0
    mi = tc["moe_intermediate_size"]
    si = tc["shared_expert_intermediate_size"]
    lnkh = tc["linear_num_key_heads"]
    lnvh = tc["linear_num_value_heads"]
    lkd = tc["linear_key_head_dim"]
    lvd = tc["linear_value_head_dim"]
    lck = tc["linear_conv_kernel_dim"]
    inh = tc["indexer_n_heads"]
    ikvh = tc["indexer_kv_heads"]
    ihd = tc["indexer_head_dim"]
    icr = tc["indexer_compress_ratio"]
    ibud = tc["indexer_budget"]

    ple_ids = tc.get("ple_layer_ids") or []
    ple_layer_idx = (ple_ids[0] - 1) if ple_ids else -1
    pe = tc.get("ple_embed_dim", H)
    pck = tc.get("ple_conv_kernel_size", 4)
    ngram_size = tc.get("ngram_size", 3)
    heads_per_ngram = tc.get("heads_per_ngram", 8)
    ngram_base = tc.get("ngram_vocab_size_base", 10000000)
    ngram_div = tc.get("make_ngram_vocab_size_divisible_by", 512)
    seed = tc.get("seed", 1234)

    bos_id = tc.get("bos_token_id", 248044)
    eos_raw = tc.get("eos_token_id", 248044)
    eos_id = eos_raw[0] if isinstance(eos_raw, list) else eos_raw
    eps = tc.get("rms_norm_eps", 1e-6)
    mtp_enabled = 1 if (tc.get("mtp_num_hidden_layers", 0) > 0 and any(k.startswith("mtp.") for k in weight_map)) else 0

    ltypes_cfg = tc.get("layer_types") or [
        ("full_attention" if (i + 1) % full_int == 0 else "linear_attention") for i in range(L)
    ]
    layer_types_arr = bytes([1 if t == "full_attention" else 0 for t in ltypes_cfg] + [0] * (64 - L))

    routed_dt = DTYPE_MAP[args.routed_quant]
    other_dt = DTYPE_MAP[args.other_quant]
    engram_dt = DTYPE_MAP[args.engram_quant]

    # Collect per-shard tensor list
    shard_to_tensors: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if k.startswith("model.visual.") or k.endswith(".weight_scale_inv") or k.endswith(".weight_scale"):
            continue
        shard_to_tensors.setdefault(sh, []).append(k)

    engram_weight_scale = 1.0
    for k, sh in weight_map.items():
        if k.endswith(".ngram_embedding.weight_scale"):
            if args.source_dir:
                engram_weight_scale = read_local_scalar_tensor(os.path.join(args.source_dir, sh), k)
            else:
                engram_weight_scale = read_remote_scalar_tensor(sh, k)
            print(f"[repack] Extracted {k} = {engram_weight_scale}", flush=True)
            break

    tmp_dir = os.path.join(args.out_dir, "_tmp_repack")
    if os.path.isdir(tmp_dir):
        for fn in os.listdir(tmp_dir):
            if fn in ("routed.bin", "resident.bin", "embed.bin") or (fn.startswith("eng_") and fn.endswith(".bin")):
                os.remove(os.path.join(tmp_dir, fn))
    os.makedirs(tmp_dir, exist_ok=True)

    # Try packaging tokenizer if present
    tok_blobs = {}
    for fname in ("tiktoken.model", "tokenizer_config.json"):
        try:
            tok_blobs[fname] = fetch_meta(fname)
        except Exception:
            pass
    if tok_blobs:
        pack_tokenizer(tok_blobs, os.path.join(args.out_dir, "tokenizer.qw4"), eos_id, bos_id)

    # Plan routed experts file layout upfront from known config dimensions!
    gu_row_b = row_bytes(routed_dt, H)
    dn_row_b = row_bytes(routed_dt, mi)
    exp_gu_bytes = (2 * mi) * gu_row_b
    exp_dn_bytes = H * dn_row_b
    exp_stride = align_up(exp_gu_bytes + exp_dn_bytes, 4096)
    total_exp_layers = L + (1 if mtp_enabled else 0)
    routed_size = total_exp_layers * E * exp_stride

    routed_tmp = os.path.join(tmp_dir, "routed.bin")
    with open(routed_tmp, "wb") as rf:
        if routed_size > 0:
            rf.truncate(routed_size)

    resident_tmp = os.path.join(tmp_dir, "resident.bin")
    embed_tmp = os.path.join(tmp_dir, "embed.bin")
    res_f = open(resident_tmp, "wb")
    emb_f = open(embed_tmp, "wb")
    res_off = 0
    emb_off = 0
    tensor_entries = []  # (name, dtype_id, ndim, dims4, offset, nbytes)

    # Engram metadata + disk-backed shard files (zero full-table RAM buffering!)
    engram_shard_paths: dict[int, str] = {}
    engram_total_rows = 0
    ng_heads = (ngram_size - 1) * heads_per_ngram
    ng_head_dim = pe // max(ng_heads, 1)
    head_vocab_sizes = []
    head_offsets = []
    off_acc = 0
    for hidx in range(ng_heads):
        sz = find_nth_prime_after(ngram_base - 1, hidx + 1)
        head_vocab_sizes.append(sz)
        head_offsets.append(off_acc)
        off_acc += sz
    padded_ngram_vocab = math.ceil(off_acc / ngram_div) * ngram_div if off_acc > 0 else 0
    ng_row_b = row_bytes(engram_dt, ng_head_dim)
    layer_mults = build_layer_multipliers(vocab_size, ngram_size, 0, seed) if ple_layer_idx >= 0 else [1] * 8

    # Stream each safetensors shard exactly ONCE
    routed_f = open(routed_tmp, "r+b")
    shard_names = sorted(shard_to_tensors.keys())
    total_shards = len(shard_names)
    try:
        for s_num, shard_name in enumerate(shard_names, start=1):
            if args.source_dir:
                shard_path = os.path.join(args.source_dir, shard_name)
                unlink_after = False
                print(f"[repack] Shard {s_num}/{total_shards}: {shard_name}", flush=True)
            else:
                shard_path = os.path.join(tmp_dir, os.path.basename(shard_name))
                part_path = shard_path + ".part"
                url = f"https://huggingface.co/{args.hf_repo}/resolve/main/{shard_name}"
                print(f"[repack] Downloading shard {s_num}/{total_shards}: {shard_name}...", flush=True)
                cmd = [
                    "curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
                    "-C", "-", "-sS",
                ]
                hf_tok = os.environ.get("HF_TOKEN", "").strip()
                if hf_tok:
                    cmd.extend(["-H", f"Authorization: Bearer {hf_tok}"])
                cmd.extend(["-o", part_path, url])
                subprocess.run(cmd, check=True)
                os.replace(part_path, shard_path)
                unlink_after = True

            with open(shard_path, "rb") as sf:
                data_base, st_hdr = read_safetensors_header(sf)
                for k in sorted(st_hdr.keys()):
                    if k == "__metadata__" or k.startswith("model.visual.") or k.endswith(".weight_scale_inv") or k.endswith(".weight_scale"):
                        continue
                    if k.endswith(".layer_multipliers") or k.endswith(".ngram_heads_offsets") or k.endswith(".ngram_heads_vocab_sizes"):
                        continue
                    meta = st_hdr[k]
                    st_dt = meta["dtype"]
                    shape = meta["shape"]
                    o0, o1 = meta["data_offsets"]

                    # Engram shards (chunked streaming for low RAM)
                    m_sh = re.search(r"\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$", k)
                    m_single = re.search(r"\.ple\.ple_embedding\.ngram_embedding\.weight$", k)
                    if m_sh or m_single:
                        sh_idx = int(m_sh.group(1)) if m_sh else 0
                        rows_here = shape[0]
                        cols_here = shape[1]
                        elem_b = DTYPE_ELEM_BYTES[st_dt]
                        chunk_rows = 65536
                        engram_shard_paths[sh_idx] = os.path.join(tmp_dir, f"eng_{sh_idx:04d}.bin")
                        with open(engram_shard_paths[sh_idx], "wb") as esf:
                            sf.seek(data_base + o0)
                            r_done = 0
                            while r_done < rows_here:
                                r_cnt = min(chunk_rows, rows_here - r_done)
                                raw_c = sf.read(r_cnt * cols_here * elem_b)
                                if st_dt == "F8_E4M3":
                                    f32_c = qlib.decode_fp8_scalar_to_f32(raw_c, engram_weight_scale)
                                else:
                                    f32_c = qlib.decode_to_f32(raw_c, st_dt, [r_cnt, cols_here])
                                esf.write(qlib.pack_rows(f32_c, r_cnt, cols_here, engram_dt))
                                r_done += r_cnt
                        engram_total_rows += rows_here
                        continue

                    norm_name = normalize_tensor_name(k)
                    if norm_name is None:
                        continue

                    # Unfused 2D routed experts (FP8 checkpoints): experts.{E}.{gate_proj,up_proj,down_proj}.weight
                    m_unfused = re.match(r"^(mtp\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$", norm_name)
                    if m_unfused:
                        lay = L if m_unfused.group(1) else int(m_unfused.group(2))
                        ex = int(m_unfused.group(3))
                        kind = m_unfused.group(4)
                        global_idx = lay * E + ex
                        sf.seek(data_base + o0)
                        raw = sf.read(o1 - o0)
                        scale_raw = None
                        if st_dt == "F8_E4M3":
                            sk = k + "_scale_inv"
                            smeta = st_hdr[sk]
                            sf.seek(data_base + smeta["data_offsets"][0])
                            scale_raw = sf.read(smeta["data_offsets"][1] - smeta["data_offsets"][0])
                        f32 = qlib.decode_to_f32(raw, st_dt, shape, scale_raw)
                        if kind == "gate_proj":
                            assert shape == [mi, H], f"{k} shape {shape} != [{mi}, {H}]"
                            packed = qlib.pack_rows(f32, mi, H, routed_dt)
                            in_exp_off = 0
                        elif kind == "up_proj":
                            assert shape == [mi, H], f"{k} shape {shape} != [{mi}, {H}]"
                            packed = qlib.pack_rows(f32, mi, H, routed_dt)
                            in_exp_off = mi * gu_row_b
                        else:
                            assert shape == [H, mi], f"{k} shape {shape} != [{H}, {mi}]"
                            packed = qlib.pack_rows(f32, H, mi, routed_dt)
                            in_exp_off = exp_gu_bytes
                        routed_f.seek(global_idx * exp_stride + in_exp_off)
                        routed_f.write(packed)
                        continue

                    # Fused 3D routed experts (BF16 checkpoints) -> routed_tmp
                    m_gu = re.match(r"^(mtp\.)?layers\.(\d+)\.mlp\.experts\.gate_up_proj$", norm_name)
                    m_dn = re.match(r"^(mtp\.)?layers\.(\d+)\.mlp\.experts\.down_proj$", norm_name)
                    if m_gu or m_dn:
                        sf.seek(data_base + o0)
                        raw = sf.read(o1 - o0)
                        scale_raw = None
                        if st_dt == "F8_E4M3":
                            sk = k + "_scale_inv"
                            smeta = st_hdr[sk]
                            sf.seek(data_base + smeta["data_offsets"][0])
                            scale_raw = sf.read(smeta["data_offsets"][1] - smeta["data_offsets"][0])
                        f32 = qlib.decode_to_f32(raw, st_dt, shape, scale_raw)
                        is_mtp = bool((m_gu or m_dn).group(1))
                        lay = L if is_mtp else int((m_gu or m_dn).group(2))
                        rows_per_exp = (2 * mi) if m_gu else H
                        cols_per_exp = H if m_gu else mi
                        packed_exp = qlib.pack_rows(f32, E * rows_per_exp, cols_per_exp, routed_dt)
                        bytes_per_exp = rows_per_exp * row_bytes(routed_dt, cols_per_exp)
                        in_exp_off = 0 if m_gu else exp_gu_bytes
                        for ex in range(E):
                            global_idx = lay * E + ex
                            routed_f.seek(global_idx * exp_stride + in_exp_off)
                            routed_f.write(packed_exp[ex * bytes_per_exp:(ex + 1) * bytes_per_exp])
                        continue

                    # Non-routed tensor
                    # Reshape conv1d [C, 1, K] -> [C, K]
                    if len(shape) == 3 and shape[1] == 1:
                        shape = [shape[0], shape[2]]
                    if len(shape) == 1:
                        rows, cols = 1, shape[0]
                    else:
                        rows = 1
                        for d in shape[:-1]:
                            rows *= d
                        cols = shape[-1]

                    t_dt = classify_target_dtype(norm_name, shape, other_dt)
                    dims4 = [shape[i] if i < len(shape) else 1 for i in range(4)]
                    to_embed = (norm_name == "embed_tokens" and bool(args.embed_odirect))

                    if len(shape) == 2 and rows * cols > 16_000_000 and st_dt != "F8_E4M3":
                        # Low-RAM row-chunked streaming decode + pack (e.g., embed_tokens & lm_head)
                        elem_b = DTYPE_ELEM_BYTES[st_dt]
                        chunk_rows = 8192
                        sf.seek(data_base + o0)
                        if to_embed:
                            off_start = align_up(emb_off, 64)
                            if off_start > emb_off:
                                emb_f.write(b"\x00" * (off_start - emb_off))
                            target_f = emb_f
                        else:
                            off_start = align_up(res_off, 64)
                            if off_start > res_off:
                                res_f.write(b"\x00" * (off_start - res_off))
                            target_f = res_f

                        total_packed = 0
                        r_done = 0
                        while r_done < rows:
                            r_cnt = min(chunk_rows, rows - r_done)
                            raw_c = sf.read(r_cnt * cols * elem_b)
                            f32_c = qlib.decode_to_f32(raw_c, st_dt, [r_cnt, cols])
                            packed_c = qlib.pack_rows(f32_c, r_cnt, cols, t_dt)
                            target_f.write(packed_c)
                            total_packed += len(packed_c)
                            r_done += r_cnt

                        if to_embed:
                            emb_off = off_start + total_packed
                        else:
                            res_off = off_start + total_packed
                        tensor_entries.append((norm_name, t_dt, len(shape), dims4, off_start, total_packed))
                    else:
                        sf.seek(data_base + o0)
                        raw = sf.read(o1 - o0)
                        scale_raw = None
                        if st_dt == "F8_E4M3":
                            sk = k + "_scale_inv"
                            smeta = st_hdr[sk]
                            sf.seek(data_base + smeta["data_offsets"][0])
                            scale_raw = sf.read(smeta["data_offsets"][1] - smeta["data_offsets"][0])
                        f32 = qlib.decode_to_f32(raw, st_dt, shape, scale_raw)
                        packed = qlib.pack_rows(f32, rows, cols, t_dt)

                        if to_embed:
                            emb_off_cur = align_up(emb_off, 64)
                            if emb_off_cur > emb_off:
                                emb_f.write(b"\x00" * (emb_off_cur - emb_off))
                            emb_f.write(packed)
                            emb_off = emb_off_cur + len(packed)
                            tensor_entries.append((norm_name, t_dt, len(shape), dims4, emb_off_cur, len(packed)))
                        else:
                            res_off_cur = align_up(res_off, 64)
                            if res_off_cur > res_off:
                                res_f.write(b"\x00" * (res_off_cur - res_off))
                            res_f.write(packed)
                            res_off = res_off_cur + len(packed)
                            tensor_entries.append((norm_name, t_dt, len(shape), dims4, res_off_cur, len(packed)))

            if unlink_after:
                os.remove(shard_path)
    finally:
        routed_f.close()

    res_f.close()
    emb_f.close()

    # Assemble final qwen4_s26u.bin
    hdr_size = 512 # struct Qw4ModelHeader exact packed size check below
    tensor_entry_fmt = "<96sII4IQQ"
    tensor_entry_sz = struct.calcsize(tensor_entry_fmt)
    table_off = 4096
    res_offset = align_up(table_off + len(tensor_entries) * tensor_entry_sz, 4096)
    res_size_aligned = align_up(res_off, 4096)
    emb_offset = res_offset + res_size_aligned
    emb_size_aligned = align_up(emb_off, 4096)
    routed_offset = emb_offset + emb_size_aligned

    flags = (1 if mtp_enabled else 0) | ((1 if args.embed_odirect else 0) << 1) | ((1 if norm_topk else 0) << 2)
    hdr_bytes = struct.pack(
        "<8s9Iff16Ii4If2I2i64sI10Q",
        b"QW4S26U\x00",
        1,
        flags,
        vocab_size,
        H,
        L,
        full_int,
        nh,
        nkv,
        hd,
        float(partial_rotary),
        float(rope_theta),
        hc_count,
        hc_lowrank,
        E,
        topk,
        mi,
        si,
        lnkh,
        lnvh,
        lkd,
        lvd,
        lck,
        inh,
        ikvh,
        ihd,
        icr,
        ibud,
        ple_layer_idx,
        pe,
        pck,
        ngram_size,
        heads_per_ngram,
        float(eps),
        routed_dt,
        mtp_enabled,
        bos_id,
        eos_id,
        layer_types_arr,
        len(tensor_entries),
        table_off,
        res_offset,
        res_off,
        emb_offset,
        emb_off,
        routed_offset,
        routed_size,
        exp_gu_bytes,
        exp_dn_bytes,
        exp_stride,
    )

    model_out = os.path.join(args.out_dir, "qwen4_s26u.bin")
    with open(model_out, "wb") as mf:
        mf.write(hdr_bytes)
        mf.write(b"\x00" * (table_off - len(hdr_bytes)))
        for nm, t_dt, ndim, dims4, off, nbytes in tensor_entries:
            nb = nm.encode("utf-8")[:95]
            mf.write(struct.pack(tensor_entry_fmt, nb, t_dt, ndim, dims4[0], dims4[1], dims4[2], dims4[3], off, nbytes))
        cur = mf.tell()
        if res_offset > cur:
            mf.write(b"\x00" * (res_offset - cur))
        with open(resident_tmp, "rb") as rf:
            while chunk := rf.read(4 * 1024 * 1024):
                mf.write(chunk)
        cur = mf.tell()
        if emb_offset > cur:
            mf.write(b"\x00" * (emb_offset - cur))
        with open(embed_tmp, "rb") as ef:
            while chunk := ef.read(4 * 1024 * 1024):
                mf.write(chunk)
        cur = mf.tell()
        if routed_offset > cur:
            mf.write(b"\x00" * (routed_offset - cur))
        with open(routed_tmp, "rb") as rf:
            while chunk := rf.read(4 * 1024 * 1024):
                mf.write(chunk)

    # Assemble final engram_int4.bin if PLE shards exist
    engram_out = os.path.join(args.out_dir, "engram_int4.bin")
    engram_bytes = 0
    if engram_shard_paths:
        table_off_eng = 4096
        lm_pad = (layer_mults + [1] * 8)[:8]
        hvs_pad = (head_vocab_sizes + [1] * 32)[:32]
        hof_pad = (head_offsets + [0] * 32)[:32]
        eng_hdr = struct.pack(
            "<8s7Ii2Q8q32Q32Q",
            b"QW4ENG4\x00",
            1,
            engram_dt,
            ngram_size,
            heads_per_ngram,
            ng_heads,
            ng_head_dim,
            ng_row_b,
            eos_id,
            engram_total_rows,
            table_off_eng,
            *lm_pad,
            *hvs_pad,
            *hof_pad,
        )
        with open(engram_out, "wb") as ef:
            ef.write(eng_hdr)
            ef.write(b"\x00" * (table_off_eng - len(eng_hdr)))
            for sidx in sorted(engram_shard_paths.keys()):
                sp = engram_shard_paths[sidx]
                with open(sp, "rb") as sf_e:
                    while chunk := sf_e.read(4 * 1024 * 1024):
                        ef.write(chunk)
                os.remove(sp)
        engram_bytes = os.path.getsize(engram_out)

    # Clean tmp files
    for p in (routed_tmp, resident_tmp, embed_tmp):
        if os.path.exists(p):
            os.remove(p)
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    model_gb = os.path.getsize(model_out) / 1e9
    eng_gb = engram_bytes / 1e9
    print(f"[repack] Done -> {model_out} ({model_gb:.3f} GB) + {engram_out} ({eng_gb:.3f} GB)")
    print(f"[repack] Resident dense pool: {res_off/1e9:.3f} GB | O_DIRECT embed: {emb_off/1e9:.3f} GB | Routed ({args.routed_quant}): {routed_size/1e9:.3f} GB")


if __name__ == "__main__":
    main()
