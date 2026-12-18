#!/usr/bin/env python3
"""verify_gguf_goblin.py - read-only GGUF checker: tensor-by-tensor diff + chat-template diff + junk scan.

Agent toolbox (Maintainer, 2026-12-17). Stdlib only. Never loads or runs the model: reads the header, hashes each
tensor's raw bytes from disk, and compares. Idea credit: Junk GPU Lab (GGUF goblin / tensor + template diff idea);
GGUF layout per the public ggml GGUF specification. Written from scratch.

Usage:
  python verify_gguf_goblin.py scan  MODEL.gguf [--json OUT.json]
  python verify_gguf_goblin.py diff  REFERENCE.gguf CANDIDATE.gguf [--json OUT.json] [--show-template-diff]
  python verify_gguf_goblin.py manifest MODEL.gguf -o manifest.json
  python verify_gguf_goblin.py verify MODEL.gguf manifest.json
Split models (-00001-of-0000N.gguf): pass the first shard; all shards are read.

Exit codes: 0 = clean / identical, 1 = differences or HIGH findings, 2 = could not parse.
A clean result is a tripwire, not a verdict: it cannot see behaviour trained into weights.
"""
from __future__ import annotations
import argparse, difflib, hashlib, json, os, re, struct, sys
from pathlib import Path

# ggml type id -> (name, block size in elements, bytes per block). Unknown ids -> size unknown.
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
         6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
         18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
         22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
         27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
         34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17)}
KV_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
MAX_STR = 512 * 1024 * 1024
SUSPECT = [
    ("HIGH", "template injection construct", re.compile(r"(__class__|__globals__|__subclasses__|__builtins__|\blipsum\b|\bcycler\b|\bjoiner\b|\bpopen\b|\bos\.system\b|\bsubprocess\b|\beval\(|\bexec\(|{%-?\s*(include|import|extends)\b|\|\s*attr\s*\()")),
    ("HIGH", "shell / download command", re.compile(r"(?i)(powershell|cmd\.exe|\bcurl\s|\bwget\s|invoke-webrequest|\biex\b|bash\s+-c|/bin/sh)")),
    ("MEDIUM", "hidden directive phrase", re.compile(r"(?i)(\[system directive\]|ignore (all )?previous|disregard (the|all) (previous|above)|you must (always|never))")),
    ("MEDIUM", "URL", re.compile(r"(?i)(https?://|www\.)")),
    ("MEDIUM", "invisible / bidi characters", re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")),
]
BRANCH_RE = re.compile(r"{%-?\s*(?:el)?if\s+([^%]*?)-?%}")


class GgufError(Exception):
    pass


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise GgufError("unexpected end of file")
        return b

    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        if n > MAX_STR:
            raise GgufError(f"absurd string length {n}")
        return self.read(n).decode("utf-8", "replace")

    def value(self, t, keep=True):
        if t in KV_FIXED:
            b = self.read(KV_FIXED[t])
            if not keep:
                return None
            fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            return struct.unpack(fmt, b)[0]
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32(); n = self.u64()
            if n > 50_000_000:
                raise GgufError(f"absurd array length {n}")
            if et == 8 and keep:
                h = hashlib.sha256()
                for _ in range(n):
                    s = self.string(); h.update(struct.pack("<Q", len(s))); h.update(s.encode("utf-8", "replace"))
                return {"array_len": n, "sha256": h.hexdigest()}
            for _ in range(n):
                self.value(et, keep=False)
            return {"array_len": n} if keep else None
        raise GgufError(f"unknown metadata value type {t}")


def parse_one(path: Path) -> dict:
    size = path.stat().st_size
    with open(path, "rb") as f:
        r = Reader(f)
        if r.read(4) != b"GGUF":
            raise GgufError(f"{path.name}: not a GGUF file")
        ver = r.u32(); nt = r.u64(); nkv = r.u64()
        if ver not in (2, 3):
            raise GgufError(f"{path.name}: unsupported GGUF version {ver}")
        if nt > 10_000_000 or nkv > 1_000_000:
            raise GgufError(f"{path.name}: absurd counts")
        meta = {}
        dup_meta = []
        for _ in range(nkv):
            k = r.string(); t = r.u32()
            keep = k.startswith(("general.", "tokenizer.chat_template", "split."))
            v = r.value(t, keep=keep)
            if k in meta:
                dup_meta.append(k)
            if keep:
                meta[k] = v
        tensors = []
        dup_t = []
        seen = set()
        for _ in range(nt):
            name = r.string(); nd = r.u32()
            if nd > 8:
                raise GgufError(f"{path.name}: tensor {name} has {nd} dims")
            dims = [r.u64() for _ in range(nd)]
            typ = r.u32(); off = r.u64()
            if name in seen:
                dup_t.append(name)
            seen.add(name)
            tensors.append({"name": name, "dims": dims, "type": typ, "offset": off})
        header_end = f.tell()
    align = meta.get("general.alignment", 32) or 32
    if align <= 0 or align & (align - 1):
        align = 32
    data_start = (header_end + align - 1) // align * align
    for t in tensors:
        elems = 1
        for d in t["dims"]:
            elems *= d
        tn, be, bb = TYPES.get(t["type"], (f"TYPE{t['type']}", 1, 0))
        t["type_name"] = tn
        t["nbytes"] = (elems // be * bb) if bb and elems % be == 0 else None
        t["abs"] = data_start + t["offset"]
    # hash each tensor: exact size when known, else up to the next tensor's start
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["abs"])
    findings = []
    with open(path, "rb") as f:
        for j, i in enumerate(order):
            t = tensors[i]
            nxt = tensors[order[j + 1]]["abs"] if j + 1 < len(order) else size
            n = t["nbytes"] if t["nbytes"] is not None else max(0, nxt - t["abs"])
            if t["abs"] + n > size:
                findings.append(("HIGH", f"{path.name}: tensor {t['name']} runs past end of file (truncated?)"))
                n = max(0, size - t["abs"])
            f.seek(t["abs"])
            h = hashlib.sha256(); left = n
            while left > 0:
                b = f.read(min(left, 8 << 20))
                if not b:
                    break
                h.update(b); left -= len(b)
            t["sha256"] = h.hexdigest()
            t["hashed_bytes"] = n - left
    end = 0
    for t in tensors:
        if t["nbytes"] is not None:
            e = t["abs"] + t["nbytes"]
            e = (e + align - 1) // align * align
            end = max(end, e)
    trailing = size - end if end else None
    if trailing and trailing > 0:
        findings.append(("HIGH", f"{path.name}: {trailing} bytes after the last tensor (possible hidden payload)"))
    if trailing is not None and trailing < 0:
        findings.append(("HIGH", f"{path.name}: file shorter than tensor table says"))
    for k in dup_meta:
        findings.append(("HIGH", f"{path.name}: duplicate metadata key {k}"))
    for n_ in dup_t:
        findings.append(("HIGH", f"{path.name}: duplicate tensor name {n_}"))
    offs = [t["offset"] for t in tensors]
    if len(offs) != len(set(offs)) and tensors:
        findings.append(("HIGH", f"{path.name}: tensors share an offset"))
    return {"path": str(path), "size": size, "version": ver, "meta": meta, "tensors": tensors,
            "trailing_bytes": trailing, "findings": findings}


SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def shards_of(path: Path) -> list[Path]:
    m = SHARD_RE.match(path.name)
    if not m:
        return [path]
    n = int(m.group(3))
    out = []
    for i in range(1, n + 1):
        p = path.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf")
        if not p.exists():
            raise GgufError(f"missing shard {p.name}")
        out.append(p)
    return out


def load_model(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise GgufError(f"no such file: {path}")
    parts = [parse_one(s) for s in shards_of(p)]
    meta = {}
    for part in parts:
        for k, v in part["meta"].items():
            meta.setdefault(k, v)
    tensors = {}
    for si, part in enumerate(parts):
        for t in part["tensors"]:
            tensors[t["name"]] = {**t, "shard": si + 1}
    templates = {k: v for k, v in meta.items() if k.startswith("tokenizer.chat_template") and isinstance(v, str)}
    findings = [f for part in parts for f in part["findings"]]
    return {"path": str(p), "shards": len(parts), "meta": meta, "tensors": tensors, "templates": templates,
            "findings": findings, "trailing_bytes": [part["trailing_bytes"] for part in parts]}


def scan_templates(templates: dict) -> list:
    out = []
    if not templates:
        out.append(("INFO", "no chat template stored in this file"))
    for k, tpl in templates.items():
        for sev, why, rx in SUSPECT:
            hits = rx.findall(tpl)
            if hits:
                out.append((sev, f"{k}: {why} ({len(hits)} hit(s))"))
        for cond in BRANCH_RE.findall(tpl):
            if "content" in cond and re.search(r"['\"]", cond):
                out.append(("MEDIUM", f"{k}: template branches on message content: {cond.strip()[:120]}"))
        lits = [s for s in re.split(r"{[{%#].*?[}%#]}", tpl, flags=re.S) if len(s.strip()) >= 200]
        if lits:
            out.append(("LOW", f"{k}: embeds fixed text of 200+ chars ({len(lits)} piece(s)) - read it"))
    return out


def template_report(templates: dict) -> dict:
    return {k: {"chars": len(v), "sha256": hashlib.sha256(v.encode("utf-8")).hexdigest()} for k, v in templates.items()}


def scan(path: str) -> dict:
    m = load_model(path)
    findings = list(m["findings"]) + scan_templates(m["templates"])
    return {"mode": "scan", "file": m["path"], "shards": m["shards"], "tensors": len(m["tensors"]),
            "architecture": m["meta"].get("general.architecture"), "name": m["meta"].get("general.name"),
            "templates": template_report(m["templates"]), "trailing_bytes": m["trailing_bytes"],
            "findings": [{"severity": s, "detail": d} for s, d in findings],
            "verdict": "FLAGGED" if any(s == "HIGH" for s, _ in findings) else "no HIGH findings (tripwire, not a verdict)"}


def diff(ref: str, cand: str, show_template=False) -> dict:
    a, b = load_model(ref), load_model(cand)
    ta, tb = a["tensors"], b["tensors"]
    changed, same = [], 0
    for name in sorted(set(ta) | set(tb)):
        x, y = ta.get(name), tb.get(name)
        if x is None:
            changed.append({"tensor": name, "change": "added in candidate"})
        elif y is None:
            changed.append({"tensor": name, "change": "missing in candidate"})
        elif x["type"] != y["type"] or x["dims"] != y["dims"]:
            changed.append({"tensor": name, "change": "type/shape differs",
                            "ref": [x["type_name"], x["dims"]], "cand": [y["type_name"], y["dims"]]})
        elif x["sha256"] != y["sha256"]:
            changed.append({"tensor": name, "change": "bytes differ", "type": x["type_name"]})
        else:
            same += 1
    tdiff = {}
    for k in sorted(set(a["templates"]) | set(b["templates"])):
        ra, rb = a["templates"].get(k), b["templates"].get(k)
        if ra == rb:
            tdiff[k] = {"identical": True}
        else:
            d = list(difflib.unified_diff((ra or "").splitlines(), (rb or "").splitlines(), "reference", "candidate", lineterm="", n=1))
            tdiff[k] = {"identical": False, "ref_present": ra is not None, "cand_present": rb is not None,
                        "diff_lines": len(d), "diff": d[:400] if show_template else d[:40]}
    meta_diff = []
    for k in sorted(set(a["meta"]) | set(b["meta"])):
        if k.startswith("tokenizer.chat_template") or k.startswith("split."):
            continue
        if a["meta"].get(k) != b["meta"].get(k):
            va, vb = a["meta"].get(k), b["meta"].get(k)
            meta_diff.append({"key": k, "ref": str(va)[:120], "cand": str(vb)[:120]})
    findings = [("CANDIDATE", s, d) for s, d in b["findings"] + scan_templates(b["templates"])]
    identical = not changed and all(v["identical"] for v in tdiff.values())
    return {"mode": "diff", "reference": a["path"], "candidate": b["path"],
            "tensors_reference": len(ta), "tensors_candidate": len(tb), "tensors_identical": same,
            "tensors_changed": changed, "templates": tdiff, "metadata_changed": meta_diff,
            "candidate_findings": [{"severity": s, "detail": d} for _, s, d in findings],
            "verdict": "IDENTICAL tensors + chat template" if identical else "DIFFERENCES FOUND"}


def manifest(path: str) -> dict:
    m = load_model(path)
    return {"file": m["path"], "shards": m["shards"], "templates": template_report(m["templates"]),
            "tensors": {n: {"type": t["type_name"], "dims": t["dims"], "sha256": t["sha256"]} for n, t in sorted(m["tensors"].items())}}


def verify(path: str, man_path: str) -> dict:
    man = json.loads(Path(man_path).read_text(encoding="utf-8"))
    m = load_model(path)
    changed = []
    cur = m["tensors"]
    for n in sorted(set(man["tensors"]) | set(cur)):
        x, y = man["tensors"].get(n), cur.get(n)
        if x is None: changed.append({"tensor": n, "change": "added"})
        elif y is None: changed.append({"tensor": n, "change": "missing"})
        elif x["sha256"] != y["sha256"] or x["type"] != y["type_name"] or x["dims"] != y["dims"]:
            changed.append({"tensor": n, "change": "differs"})
    tnow = template_report(m["templates"])
    tchanged = [k for k in set(man["templates"]) | set(tnow) if man["templates"].get(k) != tnow.get(k)]
    return {"mode": "verify", "file": m["path"], "tensors_changed": changed, "templates_changed": tchanged,
            "verdict": "MATCHES MANIFEST" if not changed and not tchanged else "CHANGED SINCE MANIFEST"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Read-only GGUF tensor-by-tensor + chat-template diff checker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan"); s.add_argument("model"); s.add_argument("--json")
    d = sub.add_parser("diff"); d.add_argument("reference"); d.add_argument("candidate"); d.add_argument("--json")
    d.add_argument("--show-template-diff", action="store_true")
    m = sub.add_parser("manifest"); m.add_argument("model"); m.add_argument("-o", "--out", required=True)
    v = sub.add_parser("verify"); v.add_argument("model"); v.add_argument("manifest")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "scan":
            res = scan(a.model); bad = res["verdict"] == "FLAGGED"
        elif a.cmd == "diff":
            res = diff(a.reference, a.candidate, a.show_template_diff); bad = res["verdict"] != "IDENTICAL tensors + chat template"
        elif a.cmd == "manifest":
            res = manifest(a.model)
            Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(json.dumps({"wrote": a.out, "tensors": len(res["tensors"])}))
            return 0
        else:
            res = verify(a.model, a.manifest); bad = res["verdict"] != "MATCHES MANIFEST"
    except (GgufError, OSError, ValueError, struct.error) as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 2
    out = json.dumps(res, indent=1, ensure_ascii=False)
    print(out)
    if getattr(a, "json", None):
        Path(a.json).write_text(out, encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
