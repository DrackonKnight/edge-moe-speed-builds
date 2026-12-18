#!/usr/bin/env python3
"""Create a compact Mac-Neo companion binary from an existing qwen4_s26u.bin.

Quantizes ONLY the 2D hyper-connection mixing matrices
(`*input_mix_weight_down.weight` and `*input_mix_weight_up.weight`)
from FP16 (671 MB) -> Q4_G64 (188 MB), leaving all 1D norms, conv1d, routers,
block_inject_weight, attention, shared experts, lm_head, embed_tokens, and
routed experts byte-for-byte untouched.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HDR_FMT = "<8sII" + "7I2f" + "2I" + "4I" + "5I" + "5I" + "i4I" + "fIIii" + "64B" + "I10Q"
TENT_FMT = "<96sII4IQQ"


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def q4_g64_bytes(rows: int, cols: int) -> int:
    return rows * ((cols + 63) // 64) * 36


def should_quantize_hc(name: str, dtype: int, ndim: int) -> bool:
    if dtype != 0 or ndim != 2:
        return False
    return (
        "input_mix_weight_down.weight" in name
        or "input_mix_weight_up.weight" in name
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize 2D HC mix matrices FP16 -> Q4_G64 companion file")
    ap.add_argument("--src", default=os.path.join(ROOT_DIR, "weights", "qwen4_s26u.bin"))
    ap.add_argument("--dst", default=os.path.join(ROOT_DIR, "weights", "qwen4_neo_q4hc.bin"))
    args = ap.parse_args()

    qlib_path = os.path.join(ROOT_DIR, "build", "macos", "libquant_helper.dylib")
    lib = ctypes.CDLL(qlib_path)
    lib.qh_fp16_to_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.qh_pack_rows_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p
    ]

    hdr_sz = struct.calcsize(HDR_FMT)
    tent_sz = struct.calcsize(TENT_FMT)

    with open(args.src, "rb") as sf:
        raw_hdr = sf.read(hdr_sz)
        vals = list(struct.unpack(HDR_FMT, raw_hdr))
        assert vals[0].startswith(b"QW4S26U"), f"Bad magic: {vals[0]!r}"
        n_tensors = vals[102]
        tt_off, res_off, res_sz, emb_off, emb_sz, rt_off, rt_sz = vals[103:110]

        sf.seek(tt_off)
        entries = []
        for _ in range(n_tensors):
            raw_t = sf.read(tent_sz)
            name_b, dtype, ndim, d0, d1, d2, d3, off, nb = struct.unpack(TENT_FMT, raw_t)
            name = name_b.split(b"\x00", 1)[0].decode("utf-8")
            entries.append([name, dtype, ndim, d0, d1, d2, d3, off, nb])

        tmp_dst = args.dst + ".tmp"
        new_tt_off = align_up(hdr_sz, 4096)
        new_res_off = align_up(new_tt_off + n_tensors * tent_sz, 4096)

        with open(tmp_dst, "wb") as df:
            df.write(b"\x00" * new_res_off)
            cur_res_pos = 0
            converted_cnt = 0
            saved_bytes = 0
            new_entries = []

            for name, dtype, ndim, d0, d1, d2, d3, off, nb in entries:
                if name == "embed_tokens":
                    new_entries.append((name, dtype, ndim, d0, d1, d2, d3, off, nb))
                    continue

                sf.seek(res_off + off)
                raw = sf.read(nb)

                if should_quantize_hc(name, dtype, ndim):
                    rows, cols = d0, d1
                    n_elem = rows * cols
                    f32_buf = (ctypes.c_char * (n_elem * 4))()
                    in_buf = (ctypes.c_char * len(raw)).from_buffer_copy(raw)
                    lib.qh_fp16_to_f32(in_buf, n_elem, f32_buf)
                    out_sz = q4_g64_bytes(rows, cols)
                    q_buf = (ctypes.c_uint8 * out_sz)()
                    lib.qh_pack_rows_f32(f32_buf, rows, cols, 1, q_buf)
                    packed = bytes(q_buf)
                    new_dtype = 1
                    converted_cnt += 1
                    saved_bytes += nb - len(packed)
                else:
                    packed = raw
                    new_dtype = dtype

                cur_res_pos = align_up(cur_res_pos, 4096)
                df.seek(new_res_off + cur_res_pos)
                df.write(packed)
                new_entries.append((name, new_dtype, ndim, d0, d1, d2, d3, cur_res_pos, len(packed)))
                cur_res_pos += len(packed)

            new_res_size = align_up(cur_res_pos, 4096)
            new_emb_off = new_res_off + new_res_size
            df.seek(new_emb_off)
            df.write(b"\x00" * max(0, (emb_sz + rt_sz)))  # pre-extend

            def copy_region(src_off: int, length: int, dst_off: int):
                sf.seek(src_off)
                df.seek(dst_off)
                rem = length
                chunk = 16 * 1024 * 1024
                while rem > 0:
                    buf = sf.read(min(chunk, rem))
                    if not buf:
                        raise EOFError("Unexpected EOF while copying tail regions")
                    df.write(buf)
                    rem -= len(buf)

            new_emb_size = align_up(emb_sz, 4096)
            copy_region(emb_off, emb_sz, new_emb_off)
            new_rt_off = new_emb_off + new_emb_size
            copy_region(rt_off, rt_sz, new_rt_off)

            # Write updated tensor table
            df.seek(new_tt_off)
            for name, dtype, ndim, d0, d1, d2, d3, off, nb in new_entries:
                nb_name = name.encode("utf-8")[:95] + b"\x00"
                nb_name = nb_name.ljust(96, b"\x00")
                df.write(struct.pack(TENT_FMT, nb_name, dtype, ndim, d0, d1, d2, d3, off, nb))

            # Update header
            vals[103] = new_tt_off
            vals[104] = new_res_off
            vals[105] = new_res_size
            vals[106] = new_emb_off
            vals[107] = emb_sz
            vals[108] = new_rt_off
            vals[109] = rt_sz
            df.seek(0)
            df.write(struct.pack(HDR_FMT, *vals))

        os.replace(tmp_dst, args.dst)
        print(
            f"[q4hc] Converted {converted_cnt} tensors | saved {saved_bytes / 1e6:.1f} MB | "
            f"resident {res_sz / 1e6:.1f} -> {new_res_size / 1e6:.1f} MB | dst={args.dst}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
