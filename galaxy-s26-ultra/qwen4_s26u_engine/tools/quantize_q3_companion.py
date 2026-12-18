#!/usr/bin/env python3
"""Create a compact Mac-Neo Q3_G64/Q3_G128 companion binary from qwen4_s26u.bin (read-only).

Modes:
  q3mix  (~1,012 MB resident): Q4_G64 router_gate; Q3_G64 for lm_head, hc_mix, qsa_q;
         Q3_G128 for dn_qkv, dn_z, dn_out, shared_expert, qsa_o.
  q3g128 (~  978 MB resident): Q4_G64 router_gate; Q3_G128 for all 8 weight groups.
  q3g64  (~1,054 MB resident): Q4_G64 router_gate; Q3_G64 for all 8 weight groups.
  q3q4h  (~1,076 MB resident): Q3_G64 for hc_mix, qsa_q; Q3_G128 for dn/shared/qsa_o;
         keeps lm_head in Q4_G64.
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


def row_bytes(dtype: int, cols: int) -> int:
    if dtype == 0:
        return cols * 2
    if dtype == 1:
        return ((cols + 63) // 64) * 36
    if dtype == 2:
        return ((cols + 127) // 128) * 68
    if dtype == 3:
        return ((cols + 127) // 128) * 36
    if dtype == 4:
        return ((cols + 63) // 64) * 10
    if dtype == 5:
        return cols * 4
    if dtype == 6:
        return ((cols + 63) // 64) * 28
    if dtype == 7:
        return ((cols + 127) // 128) * 52
    raise ValueError(f"Unsupported dtype: {dtype}")


def target_dtype_for_tensor(name: str, dtype: int, ndim: int, cols: int, mode: str) -> int | None:
    if ndim != 2 or dtype in (3, 4, 6, 7):
        return None
    if dtype == 0 and "mlp.gate.weight" in name and (cols % 64 == 0):
        return 1
    if cols % 128 != 0:
        return None

    is_lm = (name == "lm_head" or name == "lm_head.weight")
    is_hc = "input_mix_weight_down.weight" in name or "input_mix_weight_up.weight" in name
    is_qsa_q = "self_attn.q_proj.weight" in name
    is_qsa_o = "self_attn.o_proj.weight" in name
    is_sh = (
        "shared_expert.gate_proj.weight" in name
        or "shared_expert.up_proj.weight" in name
        or "shared_expert.down_proj.weight" in name
    )
    is_dn = (
        "linear_attn.in_proj_qkv.weight" in name
        or "linear_attn.in_proj_z.weight" in name
        or "linear_attn.out_proj.weight" in name
    )

    if mode == "q4fast":
        return 3 if (is_lm or is_sh or is_hc) else None
    if mode == "q4safe":
        if is_lm or is_sh:
            return 3
        if is_hc and dtype == 0:
            return 1
        return None
    if mode == "q4q3lm":
        if is_lm:
            return 6
        return 3 if (is_sh or is_hc) else None

    if mode == "q4compact":
        if is_lm:
            return 6
        return 2 if (is_hc or is_qsa_q or is_qsa_o or is_sh or is_dn) else None
    if mode == "q4g128":
        return 2 if (is_lm or is_hc or is_qsa_q or is_qsa_o or is_sh or is_dn) else None

    if not (is_lm or is_hc or is_qsa_q or is_qsa_o or is_sh or is_dn):
        return None

    if mode == "q3g128":
        return 7
    if mode == "q3g64":
        return 6
    if mode == "q3q4h":
        if is_lm:
            return None
        return 6 if (is_hc or is_qsa_q) else 7
    # q3mix
    return 6 if (is_lm or is_hc or is_qsa_q) else 7


def main() -> int:
    ap = argparse.ArgumentParser(description="Create compact Q3_G64/Q3_G128 companion binary for Mac Neo")
    ap.add_argument("--src", default=os.path.join(ROOT_DIR, "weights", "qwen4_s26u.bin"))
    ap.add_argument("--dst", default=os.path.join(ROOT_DIR, "weights", "qwen4_neo_q3.bin"))
    ap.add_argument("--mode", choices=["q3mix", "q3g128", "q3g64", "q3q4h", "q4fast", "q4safe", "q4q3lm", "q4compact", "q4g128"], default="q4compact")
    args = ap.parse_args()

    qlib_path = os.path.join(ROOT_DIR, "build", "macos", "libquant_helper.dylib")
    lib = ctypes.CDLL(qlib_path)
    lib.qw4_dequant_row.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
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
                tgt = target_dtype_for_tensor(name, dtype, ndim, d1, args.mode)

                if tgt is not None and tgt != dtype:
                    rows, cols = d0, d1
                    src_rb = row_bytes(dtype, cols)
                    dst_rb = row_bytes(tgt, cols)
                    in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
                    f32_buf = (ctypes.c_float * (rows * cols))()
                    for r in range(rows):
                        lib.qw4_dequant_row(
                            ctypes.byref(in_buf, r * src_rb),
                            dtype,
                            cols,
                            ctypes.byref(f32_buf, r * cols * 4),
                        )
                    q_buf = (ctypes.c_uint8 * (rows * dst_rb))()
                    lib.qh_pack_rows_f32(f32_buf, rows, cols, tgt, q_buf)
                    packed = bytes(q_buf)
                    new_dtype = tgt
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
            df.write(b"\x00" * max(0, (emb_sz + rt_sz)))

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

            df.seek(new_tt_off)
            for name, dtype, ndim, d0, d1, d2, d3, off, nb in new_entries:
                nb_name = name.encode("utf-8")[:95] + b"\x00"
                nb_name = nb_name.ljust(96, b"\x00")
                df.write(struct.pack(TENT_FMT, nb_name, dtype, ndim, d0, d1, d2, d3, off, nb))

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
            f"[{args.mode}] Converted {converted_cnt} tensors | saved {saved_bytes / 1e6:.1f} MB | "
            f"resident {res_sz / 1e6:.1f} -> {new_res_size / 1e6:.1f} MB | dst={args.dst}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
