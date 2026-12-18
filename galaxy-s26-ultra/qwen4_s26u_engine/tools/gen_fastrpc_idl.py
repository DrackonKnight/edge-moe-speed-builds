#!/usr/bin/env python3
"""Deterministic FastRPC IDL -> C header/stub/skel code generator.

Implements Qualcomm FastRPC multi-domain (`remote_handle64`) wire ABI:
- Method 0: open(in string uri, rout remote_handle64 h) -> remote_handle64_open
- Method 1: close(in remote_handle64 h) -> remote_handle64_close
- Methods 2+: user methods dispatching via `<iface>_skel_handle_invoke(h, sc, pra)`
"""

from __future__ import annotations

import os
import re
import sys

TYPE_INFO = {
    "int8": ("int8_t", 1, 1),
    "uint8": ("uint8_t", 1, 1),
    "octet": ("uint8_t", 1, 1),
    "int16": ("int16_t", 2, 2),
    "uint16": ("uint16_t", 2, 2),
    "int32": ("int32_t", 4, 4),
    "uint32": ("uint32_t", 4, 4),
    "long": ("int32_t", 4, 4),
    "int64": ("int64_t", 8, 8),
    "uint64": ("uint64_t", 8, 8),
    "float": ("float", 4, 4),
    "double": ("double", 8, 8),
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parse_idl(idl_path: str):
    raw = strip_comments(open(idl_path, "r", encoding="utf-8").read())
    m = re.search(r"interface\s+(\w+)\s*(?::\s*(\w+))?\s*\{(.*?)\}\s*;", raw, flags=re.S)
    if not m:
        raise ValueError(f"Could not find interface block in {idl_path}")
    iface = m.group(1)
    base = m.group(2) or ""
    body = m.group(3)
    methods = []
    for mm in re.finditer(r"AEEResult\s+(\w+)\s*\((.*?)\)\s*;", body, flags=re.S):
        mname = mm.group(1)
        pstr = mm.group(2).strip()
        params = []
        if pstr:
            for part in pstr.split(","):
                part = " ".join(part.strip().split())
                pm = re.match(r"^(in|rout)\s+sequence<\s*(\w+)\s*>\s+(\w+)$", part)
                if pm:
                    params.append(("seq", pm.group(1), pm.group(2), pm.group(3)))
                    continue
                pm = re.match(r"^(in|rout)\s+(\w+)\s+(\w+)$", part)
                if pm:
                    params.append(("prim", pm.group(1), pm.group(2), pm.group(3)))
                    continue
                raise ValueError(f"Unsupported IDL parameter syntax: {part!r}")
        methods.append((mname, params))
    return iface, base, methods


def compute_layout(params):
    prim_in = []
    prim_out = []
    seq_in = []
    seq_out = []
    in_off = 0
    out_off = 0

    for idx, (kind, direction, ty, name) in enumerate(params):
        ctype, sz, al = TYPE_INFO[ty]
        if kind == "prim" and direction == "in":
            in_off = align_up(in_off, al)
            prim_in.append((idx, ty, ctype, sz, in_off, name))
            in_off += sz
        elif kind == "prim" and direction == "rout":
            out_off = align_up(out_off, al)
            prim_out.append((idx, ty, ctype, sz, out_off, name))
            out_off += sz
        elif kind == "seq" and direction == "in":
            in_off = align_up(in_off, 4)
            seq_in.append((idx, ty, ctype, sz, in_off, len(seq_in), name))
            in_off += 4  # uint32 element count
        elif kind == "seq" and direction == "rout":
            in_off = align_up(in_off, 4)
            seq_out.append((idx, ty, ctype, sz, in_off, len(seq_out), name))
            in_off += 4  # uint32 capacity element count

    prim_in_size = align_up(in_off, 8) if in_off > 0 else 0
    prim_out_size = align_up(out_off, 8) if out_off > 0 else 0

    has_prim_in = (prim_in_size > 0) or (len(seq_in) > 0) or (len(seq_out) > 0)
    if has_prim_in and prim_in_size == 0:
        prim_in_size = 8
    has_prim_out = prim_out_size > 0

    n_in_bufs = (1 if has_prim_in else 0) + len(seq_in)
    n_out_bufs = (1 if has_prim_out else 0) + len(seq_out)

    return {
        "prim_in": prim_in,
        "prim_out": prim_out,
        "seq_in": seq_in,
        "seq_out": seq_out,
        "prim_in_size": prim_in_size,
        "prim_out_size": prim_out_size,
        "has_prim_in": has_prim_in,
        "has_prim_out": has_prim_out,
        "n_in_bufs": n_in_bufs,
        "n_out_bufs": n_out_bufs,
    }


def c_sig_params(iface, params, is_impl=False):
    parts = ["remote_handle64 _h"]
    for kind, direction, ty, name in params:
        ctype = TYPE_INFO[ty][0]
        if kind == "prim" and direction == "in":
            parts.append(f"{ctype} {name}")
        elif kind == "prim" and direction == "rout":
            parts.append(f"{ctype} *{name}")
        elif kind == "seq" and direction == "in":
            parts.append(f"const {ctype} *{name}")
            parts.append(f"int {name}Len")
        elif kind == "seq" and direction == "rout":
            parts.append(f"{ctype} *{name}")
            parts.append(f"int {name}Len")
    return ", ".join(parts)


def generate_files(idl_path: str, out_dir: str):
    iface, base, methods = parse_idl(idl_path)
    os.makedirs(out_dir, exist_ok=True)
    guard = f"_{iface.upper()}_H"

    # 1. Header
    h_lines = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "#include <stdint.h>",
        '#include "AEEStdDef.h"',
        '#include "remote.h"',
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f"#define {iface}_URI \"file:///lib{iface}_skel.so?{iface}_skel_handle_invoke&_modver=1.0\"",
        "",
        f"int {iface}_open(const char *uri, remote_handle64 *h);",
        f"int {iface}_close(remote_handle64 h);",
    ]
    for mname, params in methods:
        h_lines.append(f"AEEResult {iface}_{mname}({c_sig_params(iface, params)});")
    h_lines += ["", "#ifdef __cplusplus", "}", "#endif", f"#endif /* {guard} */", ""]
    open(os.path.join(out_dir, f"{iface}.h"), "w").write("\n".join(h_lines))

    # 2. Stub (.c)
    s_lines = [
        f'#include "{iface}.h"',
        '#include "AEEStdErr.h"',
        "#include <string.h>",
        "#include <stdint.h>",
        "",
        f"int {iface}_open(const char *uri, remote_handle64 *h) {{",
        "    return remote_handle64_open(uri, h);",
        "}",
        "",
        f"int {iface}_close(remote_handle64 h) {{",
        "    return remote_handle64_close(h);",
        "}",
        "",
    ]
    start_mid = 2 if base == "remote_handle64" else 0
    for idx, (mname, params) in enumerate(methods):
        mid = start_mid + idx
        lay = compute_layout(params)
        s_lines.append(f"AEEResult {iface}_{mname}({c_sig_params(iface, params)}) {{")
        n_total = lay["n_in_bufs"] + lay["n_out_bufs"]
        if n_total > 0:
            s_lines.append(f"    remote_arg _pra[{n_total}];")
            s_lines.append(f"    memset(_pra, 0, sizeof(_pra));")
        else:
            s_lines.append("    remote_arg *_pra = 0;")
        if lay["has_prim_in"]:
            s_lines.append(f"    uint8_t _primIn[{lay['prim_in_size']}];")
            s_lines.append("    memset(_primIn, 0, sizeof(_primIn));")
            s_lines.append("    _pra[0].buf.pv = (void *)_primIn;")
            s_lines.append("    _pra[0].buf.nLen = sizeof(_primIn);")
        if lay["has_prim_out"]:
            s_lines.append(f"    uint8_t _primROut[{lay['prim_out_size']}];")
            s_lines.append("    memset(_primROut, 0, sizeof(_primROut));")
            s_lines.append(f"    _pra[{lay['n_in_bufs']}].buf.pv = (void *)_primROut;")
            s_lines.append(f"    _pra[{lay['n_in_bufs']}].buf.nLen = sizeof(_primROut);")

        for _, _, ctype, sz, off, name in lay["prim_in"]:
            s_lines.append(f"    memcpy(_primIn + {off}, &{name}, {sz});")
        for _, _, ctype, sz, off, sidx, name in lay["seq_in"]:
            s_lines.append(f"    {{ uint32_t _n = (uint32_t){name}Len; memcpy(_primIn + {off}, &_n, 4); }}")
            s_lines.append(f"    _pra[{1 + sidx}].buf.pv = (void *){name};")
            s_lines.append(f"    _pra[{1 + sidx}].buf.nLen = (size_t){name}Len * {sz}U;")
        out_seq_base = lay["n_in_bufs"] + (1 if lay["has_prim_out"] else 0)
        for _, _, ctype, sz, off, sidx, name in lay["seq_out"]:
            s_lines.append(f"    {{ uint32_t _n = (uint32_t){name}Len; memcpy(_primIn + {off}, &_n, 4); }}")
            s_lines.append(f"    _pra[{out_seq_base + sidx}].buf.pv = (void *){name};")
            s_lines.append(f"    _pra[{out_seq_base + sidx}].buf.nLen = (size_t){name}Len * {sz}U;")

        s_lines.append(
            f"    int _err = remote_handle64_invoke(_h, REMOTE_SCALARS_MAKEX(0, {mid}, {lay['n_in_bufs']}, {lay['n_out_bufs']}, 0, 0), _pra);"
        )
        if lay["has_prim_out"]:
            s_lines.append("    if (_err == 0) {")
            for _, _, ctype, sz, off, name in lay["prim_out"]:
                s_lines.append(f"        if ({name}) memcpy({name}, _primROut + {off}, {sz});")
            s_lines.append("    }")
        s_lines.append("    return _err;")
        s_lines.append("}")
        s_lines.append("")
    open(os.path.join(out_dir, f"{iface}_stub.c"), "w").write("\n".join(s_lines))

    # 3. Skel (.c)
    k_lines = [
        f'#include "{iface}.h"',
        '#include "AEEStdErr.h"',
        "#include <string.h>",
        "#include <stdint.h>",
        "",
        f"static int _skel_open(uint32_t _sc, remote_arg *_pra) {{",
        "    if (REMOTE_SCALARS_INBUFS(_sc) != 2 || REMOTE_SCALARS_OUTHANDLES(_sc) != 1) return AEE_EBADPARM;",
        "    if (_pra[0].buf.nLen < 4) return AEE_EBADPARM;",
        "    uint32_t _len = 0;",
        "    memcpy(&_len, _pra[0].buf.pv, 4);",
        "    if (_len == 0 || _pra[1].buf.nLen < _len) return AEE_EBADPARM;",
        "    const char *_uri = (const char *)_pra[1].buf.pv;",
        "    if (_uri[_len - 1] != '\\0') return AEE_EBADPARM;",
        f"    return {iface}_open(_uri, &(_pra[2].h64));",
        "}",
        "",
        f"static int _skel_close(uint32_t _sc, remote_arg *_pra) {{",
        "    if (REMOTE_SCALARS_INHANDLES(_sc) != 1) return AEE_EBADPARM;",
        f"    return {iface}_close(_pra[0].h64);",
        "}",
        "",
    ]

    for idx, (mname, params) in enumerate(methods):
        lay = compute_layout(params)
        k_lines.append(f"static int _skel_m_{idx}(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {{")
        k_lines.append("    (void)_pra;")
        k_lines.append(
            f"    if (REMOTE_SCALARS_INBUFS(_sc) != {lay['n_in_bufs']} || REMOTE_SCALARS_OUTBUFS(_sc) != {lay['n_out_bufs']}) return AEE_EBADPARM;"
        )
        if lay["has_prim_in"]:
            k_lines.append(f"    if (_pra[0].buf.nLen < {lay['prim_in_size']}) return AEE_EBADPARM;")
            k_lines.append("    const uint8_t *_primIn = (const uint8_t *)_pra[0].buf.pv;")
        if lay["has_prim_out"]:
            k_lines.append(f"    if (_pra[{lay['n_in_bufs']}].buf.nLen < {lay['prim_out_size']}) return AEE_EBADPARM;")
            k_lines.append(f"    uint8_t *_primROut = (uint8_t *)_pra[{lay['n_in_bufs']}].buf.pv;")

        for _, _, ctype, sz, off, name in lay["prim_in"]:
            k_lines.append(f"    {ctype} _arg_{name}; memcpy(&_arg_{name}, _primIn + {off}, {sz});")
        for _, _, ctype, sz, off, name in lay["prim_out"]:
            k_lines.append(f"    {ctype} _arg_{name} = 0;")
        for _, _, ctype, sz, off, sidx, name in lay["seq_in"]:
            k_lines.append(f"    uint32_t _arg_{name}Len = 0; memcpy(&_arg_{name}Len, _primIn + {off}, 4);")
            k_lines.append(f"    if (_pra[{1 + sidx}].buf.nLen < (size_t)_arg_{name}Len * {sz}U) return AEE_EBADPARM;")
            k_lines.append(f"    const {ctype} *_arg_{name} = (const {ctype} *)_pra[{1 + sidx}].buf.pv;")
        out_seq_base = lay["n_in_bufs"] + (1 if lay["has_prim_out"] else 0)
        for _, _, ctype, sz, off, sidx, name in lay["seq_out"]:
            k_lines.append(f"    uint32_t _arg_{name}Len = 0; memcpy(&_arg_{name}Len, _primIn + {off}, 4);")
            k_lines.append(f"    if (_pra[{out_seq_base + sidx}].buf.nLen < (size_t)_arg_{name}Len * {sz}U) return AEE_EBADPARM;")
            k_lines.append(f"    {ctype} *_arg_{name} = ({ctype} *)_pra[{out_seq_base + sidx}].buf.pv;")

        call_args = ["_h"]
        for kind, direction, ty, name in params:
            if kind == "prim" and direction == "in":
                call_args.append(f"_arg_{name}")
            elif kind == "prim" and direction == "rout":
                call_args.append(f"&_arg_{name}")
            elif kind == "seq":
                call_args.append(f"_arg_{name}")
                call_args.append(f"(int)_arg_{name}Len")

        k_lines.append(f"    int _err = {iface}_{mname}({', '.join(call_args)});")
        if lay["has_prim_out"]:
            k_lines.append("    if (_err == 0) {")
            for _, _, ctype, sz, off, name in lay["prim_out"]:
                k_lines.append(f"        memcpy(_primROut + {off}, &_arg_{name}, {sz});")
            k_lines.append("    }")
        k_lines.append("    return _err;")
        k_lines.append("}")
        k_lines.append("")

    k_lines += [
        "__attribute__((visibility(\"default\")))",
        f"int {iface}_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {{",
        "    switch (REMOTE_SCALARS_METHOD(_sc)) {",
        "        case 0: return _skel_open(_sc, _pra);",
        "        case 1: return _skel_close(_sc, _pra);",
    ]
    for idx, _ in enumerate(methods):
        mid = start_mid + idx
        k_lines.append(f"        case {mid}: return _skel_m_{idx}(_h, _sc, _pra);")
    k_lines += [
        "        default: return AEE_EUNSUPPORTED;",
        "    }",
        "}",
        "",
    ]
    open(os.path.join(out_dir, f"{iface}_skel.c"), "w").write("\n".join(k_lines))


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <path/to/iface.idl> <out_dir>", file=sys.stderr)
        sys.exit(2)
    generate_files(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
