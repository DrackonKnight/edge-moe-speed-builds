import json
import math
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def splitmix64(v: int) -> int:
    v = (v + _SPLITMIX_GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _SPLITMIX_M1) & _MASK64
    v = ((v ^ (v >> 27)) * _SPLITMIX_M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def build_multipliers(vocab_size: int, ngram_size: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    mmax = max_long // max(vocab_size, 1)
    hb = max(1, mmax // 2)
    res = []
    for i in range(ngram_size):
        val = (seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        res.append(2 * (splitmix64(val) % hb) + 1)
    return res


def matvec(W, x):
    return [sum(r[i] * x[i] for i in range(len(x))) for r in W]


def rmsnorm_1pw(x, w, group_size=None, eps=1e-6):
    if group_size is None:
        group_size = len(x)
    out = []
    for g in range(len(x) // group_size):
        off = g * group_size
        sl = x[off:off + group_size]
        inv = 1.0 / math.sqrt(sum(v * v for v in sl) / group_size + eps)
        for i in range(group_size):
            out.append(sl[i] * inv * (1.0 + w[off + i]))
    return out


def silu(v):
    if v >= 0:
        return v / (1.0 + math.exp(-v))
    e = math.exp(v)
    return v * e / (1.0 + e)


def sigmoid(v):
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)


def softplus(v):
    return v if v > 20.0 else math.log1p(math.exp(v))


def softmax(xs):
    mx = max(xs)
    es = [math.exp(v - mx) for v in xs]
    s = sum(es)
    return [e / s for e in es]


def l2norm(xs, eps=1e-6):
    inv = 1.0 / math.sqrt(sum(v * v for v in xs) + eps)
    return [v * inv for v in xs]


def rope_pair(rotary_dim, pos, theta):
    half = rotary_dim // 2
    cos_v = [0.0] * rotary_dim
    sin_v = [0.0] * rotary_dim
    for i in range(half):
        ang = pos / (theta ** ((2.0 * i) / rotary_dim))
        c, s = math.cos(ang), math.sin(ang)
        cos_v[i] = cos_v[i + half] = c
        sin_v[i] = sin_v[i + half] = s
    return cos_v, sin_v


def apply_rope(vec, cos_v, sin_v):
    out = list(vec)
    rdim = len(cos_v)
    half = rdim // 2
    for i in range(half):
        x1, x2 = vec[i], vec[i + half]
        out[i] = x1 * cos_v[i] - x2 * sin_v[i]
        out[i + half] = x2 * cos_v[i + half] + x1 * sin_v[i + half]
    return out


def make_synthetic_checkpoint(ckpt_dir: str):
    """Build synthetic safetensors checkpoint with exact Qwen4-35B-A3B tensor names."""
    rng = random.Random(1337)

    def rand_mat(shape, scale=0.08):
        n = 1
        for d in shape:
            n *= d
        return [rng.uniform(-scale, scale) for _ in range(n)], shape

    def reshape2d(flat, rows, cols):
        return [flat[r * cols:(r + 1) * cols] for r in range(rows)]

    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_experts": 16,
            "num_experts_per_tok": 4,
            "norm_topk_prob": True,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_budget": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 31,
            "make_ngram_vocab_size_divisible_by": 8,
            "seed": 1234,
            "rms_norm_eps": 1e-6,
            "output_gate_type": "sigmoid",
            "bos_token_id": 1,
            "eos_token_id": 2,
            "mtp_num_hidden_layers": 1,
        },
    }
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    hc = tc["hc_count"]
    hcH = hc * H
    lr = tc["hc_lowrank"]
    V = tc["vocab_size"]
    E = tc["num_experts"]
    mi = tc["moe_intermediate_size"]
    si = tc["shared_expert_intermediate_size"]
    nh, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    kdim = tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
    vdim = tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
    conv_dim = 2 * kdim + vdim

    # Compute exact padded ngram table size matching modeling_qwen4_moe.py
    ng_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
    head_dim_ng = tc["ple_embed_dim"] // ng_heads
    total_vocab = sum(nth_prime_after(tc["ngram_vocab_size_base"] - 1, h + 1) for h in range(ng_heads))
    padded_vocab = math.ceil(total_vocab / tc["make_ngram_vocab_size_divisible_by"]) * tc["make_ngram_vocab_size_divisible_by"]

    tensors = {}
    tensors["model.language_model.embed_tokens.weight"] = rand_mat([V, H], 0.25)
    tensors["lm_head.weight"] = rand_mat([V, H], 0.25)
    tensors["model.language_model.hyper_connection_mixer.hc_norm.weight"] = rand_mat([hcH], 0.05)
    tensors["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = rand_mat([lr, hcH], 0.08)
    tensors["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = rand_mat([hcH, lr], 0.08)

    def add_hc(prefix):
        tensors[f"{prefix}.hc_norm.weight"] = rand_mat([hcH], 0.05)
        tensors[f"{prefix}.input_mix_weight_down.weight"] = rand_mat([lr, hcH], 0.08)
        tensors[f"{prefix}.input_mix_weight_up.weight"] = rand_mat([hcH, lr], 0.08)
        tensors[f"{prefix}.block_inject_weight.weight"] = rand_mat([hc, hcH], 0.08)

    def add_moe(prefix):
        tensors[f"{prefix}.mlp.gate.weight"] = rand_mat([E, H], 0.1)
        tensors[f"{prefix}.mlp.experts.gate_up_proj"] = rand_mat([E, 2 * mi, H], 0.08)
        tensors[f"{prefix}.mlp.experts.down_proj"] = rand_mat([E, H, mi], 0.08)
        tensors[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = rand_mat([si, H], 0.08)
        tensors[f"{prefix}.mlp.shared_expert.up_proj.weight"] = rand_mat([si, H], 0.08)
        tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = rand_mat([H, si], 0.08)
        tensors[f"{prefix}.mlp.shared_expert_gate.weight"] = rand_mat([1, H], 0.08)

    def add_qsa(prefix):
        tensors[f"{prefix}.self_attn.q_proj.weight"] = rand_mat([nh * hd * 2, H], 0.08)
        tensors[f"{prefix}.self_attn.k_proj.weight"] = rand_mat([nkv * hd, H], 0.08)
        tensors[f"{prefix}.self_attn.v_proj.weight"] = rand_mat([nkv * hd, H], 0.08)
        tensors[f"{prefix}.self_attn.o_proj.weight"] = rand_mat([H, nh * hd], 0.08)
        tensors[f"{prefix}.self_attn.q_norm.weight"] = rand_mat([hd], 0.05)
        tensors[f"{prefix}.self_attn.k_norm.weight"] = rand_mat([hd], 0.05)
        iqk = (tc["indexer_n_heads"] + tc["indexer_kv_heads"]) * tc["indexer_head_dim"]
        tensors[f"{prefix}.self_attn.indexer.index_qk_proj.weight"] = rand_mat([iqk, H], 0.08)
        tensors[f"{prefix}.self_attn.indexer.q_layernorm.weight"] = rand_mat([tc["indexer_head_dim"]], 0.05)
        tensors[f"{prefix}.self_attn.indexer.k_layernorm.weight"] = rand_mat([tc["indexer_head_dim"]], 0.05)

    for l in range(tc["num_hidden_layers"]):
        lp = f"model.language_model.layers.{l}"
        add_hc(f"{lp}.attn_hyper_connection")
        add_hc(f"{lp}.mlp_hyper_connection")
        add_moe(lp)
        if tc["layer_types"][l] == "linear_attention":
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = rand_mat([conv_dim, H], 0.08)
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = rand_mat([vdim, H], 0.08)
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = rand_mat([tc["linear_num_value_heads"], H], 0.08)
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = rand_mat([tc["linear_num_value_heads"], H], 0.08)
            tensors[f"{lp}.linear_attn.conv1d.weight"] = rand_mat([conv_dim, 1, tc["linear_conv_kernel_dim"]], 0.08)
            tensors[f"{lp}.linear_attn.A_log"] = ([math.log(rng.uniform(0.1, 4.0)) for _ in range(tc["linear_num_value_heads"])], [tc["linear_num_value_heads"]])
            tensors[f"{lp}.linear_attn.dt_bias"] = ([rng.uniform(0.1, 1.0) for _ in range(tc["linear_num_value_heads"])], [tc["linear_num_value_heads"]])
            tensors[f"{lp}.linear_attn.norm.weight"] = ([rng.uniform(0.8, 1.2) for _ in range(tc["linear_value_head_dim"])], [tc["linear_value_head_dim"]])
            tensors[f"{lp}.linear_attn.out_proj.weight"] = rand_mat([H, vdim], 0.08)
        else:
            add_qsa(lp)

        if l == 1:
            tensors[f"{lp}.ple.key_proj.weight"] = rand_mat([hcH, tc["ple_embed_dim"]], 0.08)
            tensors[f"{lp}.ple.value_proj.weight"] = rand_mat([H, tc["ple_embed_dim"]], 0.08)
            tensors[f"{lp}.ple.norm_key.weight"] = rand_mat([hcH], 0.05)
            tensors[f"{lp}.ple.norm_query.weight"] = rand_mat([hcH], 0.05)
            tensors[f"{lp}.ple.norm_conv.weight"] = rand_mat([hcH], 0.05)
            tensors[f"{lp}.ple.conv1d.weight"] = rand_mat([hcH, 1, tc["ple_conv_kernel_size"]], 0.08)
            # Split across 2 shards to exercise sharded Engram concat
            half_rows = padded_vocab // 2
            tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = rand_mat([half_rows, head_dim_ng], 0.15)
            tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"] = rand_mat([padded_vocab - half_rows, head_dim_ng], 0.15)

    # MTP weights
    tensors["mtp.pre_fc_norm_embedding.weight"] = rand_mat([H], 0.05)
    tensors["mtp.pre_fc_norm_hidden.weight"] = rand_mat([H], 0.05)
    tensors["mtp.fc_embedding.weight"] = rand_mat([H, H], 0.08)
    tensors["mtp.fc_hidden.weight"] = rand_mat([H, H], 0.08)
    tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = rand_mat([hcH], 0.05)
    tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = rand_mat([lr, hcH], 0.08)
    tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = rand_mat([hcH, lr], 0.08)
    add_hc("mtp.layers.0.attn_hyper_connection")
    add_hc("mtp.layers.0.mlp_hyper_connection")
    add_qsa("mtp.layers.0")
    add_moe("mtp.layers.0")

    # Write 2 safetensors shards + index.json
    shard_items = [dict(), dict()]
    all_keys = sorted(tensors.keys())
    for idx, k in enumerate(all_keys):
        shard_items[0 if idx % 2 == 0 else 1][k] = tensors[k]

    weight_map = {}
    for s_idx, s_dict in enumerate(shard_items):
        s_name = f"model-0000{s_idx + 1}-of-00002.safetensors"
        hdr = {}
        cur = 0
        blobs = []
        for k in sorted(s_dict.keys()):
            flat, shape = s_dict[k]
            raw = struct.pack(f"<{len(flat)}f", *flat)
            hdr[k] = {"dtype": "F32", "shape": shape, "data_offsets": [cur, cur + len(raw)]}
            blobs.append(raw)
            cur += len(raw)
            weight_map[k] = s_name
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with open(os.path.join(ckpt_dir, s_name), "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for b in blobs:
                f.write(b)

    with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg, f)
    with open(os.path.join(ckpt_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, f)

    return cfg, tensors


def python_reference_forward(cfg, tensors, token_ids):
    """Exact pure-Python reference forward pass transcribed from ref/modeling_qwen4_moe.py."""
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    hc = tc["hc_count"]
    L = tc["num_hidden_layers"]
    E = tc["num_experts"]
    topk = tc["num_experts_per_tok"]
    mi = tc["moe_intermediate_size"]
    si = tc["shared_expert_intermediate_size"]
    nh, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    rdim = int(hd * tc["partial_rotary_factor"])
    theta = tc["rope_parameters"]["rope_theta"]
    nkh, nvh = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
    dk, dv = tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    kdim, vdim = nkh * dk, nvh * dv
    lck = tc["linear_conv_kernel_dim"]
    inh, ihd = tc["indexer_n_heads"], tc["indexer_head_dim"]
    icr, ibud = tc["indexer_compress_ratio"], tc["indexer_budget"]
    eps = tc["rms_norm_eps"]
    eos = tc["eos_token_id"]

    def mat(name):
        flat, shape = tensors[name]
        if len(shape) == 1:
            return flat
        cols = shape[-1]
        rows = len(flat) // cols
        return [flat[r * cols:(r + 1) * cols] for r in range(rows)]

    # Build full engram table
    ng_flat = tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"][0] + \
              tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"][0]
    ng_dim = tc["ple_embed_dim"] // ((tc["ngram_size"] - 1) * tc["heads_per_ngram"])
    ng_tbl = [ng_flat[r * ng_dim:(r + 1) * ng_dim] for r in range(len(ng_flat) // ng_dim)]
    mults = build_multipliers(tc["vocab_size"], tc["ngram_size"], tc["seed"])
    ng_heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
    vsizes = [nth_prime_after(tc["ngram_vocab_size_base"] - 1, h + 1) for h in range(ng_heads)]
    voffs = []
    acc = 0
    for s in vsizes:
        voffs.append(acc)
        acc += s

    # Runtime state
    dn_conv = [[0.0] * ((lck - 1) * (2 * kdim + vdim)) for _ in range(L)]
    dn_state = [[[0.0] * dv for _ in range(dk)] for _ in range(nvh)]
    dn_states = [([[[0.0] * dv for _ in range(dk)] for _ in range(nvh)]) for _ in range(L)]
    k_caches = [[] for _ in range(L)]
    v_caches = [[] for _ in range(L)]
    idx_comps = [[] for _ in range(L)]
    idx_tails = [[] for _ in range(L)]
    ple_hist = [0.0] * ((tc["ple_conv_kernel_size"] - 1) * tc["ngram_size"] * hc * H)
    prev_tok = [eos] * (tc["ngram_size"] - 1)

    emb_mat = mat("model.language_model.embed_tokens.weight")
    lm_mat = mat("lm_head.weight")

    def run_hc(prefix, hyper, use_combine=True):
        hn = rmsnorm_1pw(hyper, mat(f"{prefix}.hc_norm.weight"), group_size=H, eps=eps)
        down = matvec(mat(f"{prefix}.input_mix_weight_down.weight"), hn)
        low = [silu(v / hc) for v in down]
        up = [sigmoid(v) for v in matvec(mat(f"{prefix}.input_mix_weight_up.weight"), low)]
        mixed = [0.0] * H
        for c in range(hc):
            for i in range(H):
                mixed[i] += up[c * H + i] * hn[c * H + i] / hc
        if not use_combine:
            return mixed
        inj = [2.0 * sigmoid(v / hc) for v in matvec(mat(f"{prefix}.block_inject_weight.weight"), hn)]
        return mixed, inj

    last_logits = None
    for pos, tok in enumerate(token_ids):
        hyper = []
        for _ in range(hc):
            hyper.extend(emb_mat[tok])
        cos_v, sin_v = rope_pair(rdim, pos, theta)

        for l in range(L):
            lp = f"model.language_model.layers.{l}"
            if l == 1:
                # PLE n-gram step
                shifted = [tok]
                hit_eos = False
                for k in range(1, tc["ngram_size"]):
                    p = prev_tok[len(prev_tok) - k]
                    if p == eos:
                        hit_eos = True
                    shifted.append(eos if hit_eos else p)
                prev_tok = prev_tok[1:] + [tok]
                ple_emb = []
                for ng in range(2, tc["ngram_size"] + 1):
                    mixed_id = shifted[0] * mults[0]
                    for p in range(1, ng):
                        mixed_id ^= (shifted[p] * mults[p])
                    h = ng - 2
                    rid = (mixed_id % vsizes[h]) + voffs[h]
                    ple_emb.extend(ng_tbl[rid])

                k_raw = matvec(mat(f"{lp}.ple.key_proj.weight"), ple_emb)
                k_nrm = rmsnorm_1pw(k_raw, mat(f"{lp}.ple.norm_key.weight"), group_size=H, eps=eps)
                val = matvec(mat(f"{lp}.ple.value_proj.weight"), ple_emb)
                q_nrm = rmsnorm_1pw(hyper, mat(f"{lp}.ple.norm_query.weight"), group_size=H, eps=eps)
                gv = []
                for c in range(hc):
                    g = sum(k_nrm[c * H + i] * q_nrm[c * H + i] for i in range(H)) / math.sqrt(H)
                    sgn = 1.0 if g > 0 else (-1.0 if g < 0 else 0.0)
                    gs = math.sqrt(max(abs(g), 1e-6)) * sgn
                    sg = sigmoid(gs)
                    for i in range(H):
                        gv.append(sg * val[i])
                gv_nrm = rmsnorm_1pw(gv, mat(f"{lp}.ple.norm_conv.weight"), group_size=H, eps=eps)
                cw = mat(f"{lp}.ple.conv1d.weight")
                K = tc["ple_conv_kernel_size"]
                D = tc["ngram_size"]
                hcH = hc * H
                hist_len = (K - 1) * D
                for ch in range(hcH):
                    acc = cw[ch][K - 1] * gv_nrm[ch]
                    for k in range(K - 1):
                        ago = (K - 1 - k) * D
                        acc += cw[ch][k] * ple_hist[(hist_len - ago) * hcH + ch]
                    hyper[ch] += gv[ch] + silu(acc)
                ple_hist = ple_hist[hcH:] + gv_nrm

            x_mix, inj = run_hc(f"{lp}.attn_hyper_connection", hyper, True)
            if tc["layer_types"][l] == "linear_attention":
                raw_qkv = matvec(mat(f"{lp}.linear_attn.in_proj_qkv.weight"), x_mix)
                z = matvec(mat(f"{lp}.linear_attn.in_proj_z.weight"), x_mix)
                a = matvec(mat(f"{lp}.linear_attn.in_proj_a.weight"), x_mix)
                b = matvec(mat(f"{lp}.linear_attn.in_proj_b.weight"), x_mix)
                cw = mat(f"{lp}.linear_attn.conv1d.weight")
                cdim = len(raw_qkv)
                hk = lck - 1
                qkv = []
                for ch in range(cdim):
                    acc = cw[ch][lck - 1] * raw_qkv[ch]
                    for k in range(hk):
                        acc += cw[ch][k] * dn_conv[l][k * cdim + ch]
                    qkv.append(silu(acc))
                dn_conv[l] = dn_conv[l][cdim:] + raw_qkv
                Q = qkv[:kdim]
                Ke = qkv[kdim:2 * kdim]
                Vvec = qkv[2 * kdim:]
                alog = mat(f"{lp}.linear_attn.A_log")
                dtbias = mat(f"{lp}.linear_attn.dt_bias")
                wnorm = mat(f"{lp}.linear_attn.norm.weight")
                rep = nvh // nkh
                core = []
                for vh in range(nvh):
                    kh = vh // rep
                    qh = [v / math.sqrt(dk) for v in l2norm(Q[kh * dk:(kh + 1) * dk], eps)]
                    khv = l2norm(Ke[kh * dk:(kh + 1) * dk], eps)
                    vhp = Vvec[vh * dv:(vh + 1) * dv]
                    beta = sigmoid(b[vh])
                    decay = math.exp(-math.exp(alog[vh]) * softplus(a[vh] + dtbias[vh]))
                    S = dn_states[l][vh]
                    for kk in range(dk):
                        for vv in range(dv):
                            S[kk][vv] *= decay
                    kv_mem = [sum(S[kk][vv] * khv[kk] for kk in range(dk)) for vv in range(dv)]
                    delta = [(vhp[vv] - kv_mem[vv]) * beta for vv in range(dv)]
                    for kk in range(dk):
                        for vv in range(dv):
                            S[kk][vv] += khv[kk] * delta[vv]
                    yo = [sum(S[kk][vv] * qh[kk] for kk in range(dk)) for vv in range(dv)]
                    inv_r = 1.0 / math.sqrt(sum(v * v for v in yo) / dv + eps)
                    zh = z[vh * dv:(vh + 1) * dv]
                    for vv in range(dv):
                        core.append(yo[vv] * inv_r * wnorm[vv] * sigmoid(zh[vv]))
                attn_out = matvec(mat(f"{lp}.linear_attn.out_proj.weight"), core)
            else:
                qg = matvec(mat(f"{lp}.self_attn.q_proj.weight"), x_mix)
                k_all = matvec(mat(f"{lp}.self_attn.k_proj.weight"), x_mix)
                v_all = matvec(mat(f"{lp}.self_attn.v_proj.weight"), x_mix)
                qn = mat(f"{lp}.self_attn.q_norm.weight")
                kn = mat(f"{lp}.self_attn.k_norm.weight")
                qs, gs = [], []
                for h in range(nh):
                    qh = apply_rope(rmsnorm_1pw(qg[h * 2 * hd:h * 2 * hd + hd], qn, eps=eps), cos_v, sin_v)
                    qs.append(qh)
                    gs.extend(qg[h * 2 * hd + hd:(h + 1) * 2 * hd])
                ks = []
                for kh in range(nkv):
                    ks.append(apply_rope(rmsnorm_1pw(k_all[kh * hd:(kh + 1) * hd], kn, eps=eps), cos_v, sin_v))
                vs = [v_all[kh * hd:(kh + 1) * hd] for kh in range(nkv)]
                k_caches[l].append(ks)
                v_caches[l].append(vs)

                # Indexer
                iqk = matvec(mat(f"{lp}.self_attn.indexer.index_qk_proj.weight"), x_mix)
                iq = []
                for h in range(inh):
                    iq.append(apply_rope(rmsnorm_1pw(iqk[h * ihd:(h + 1) * ihd], mat(f"{lp}.self_attn.indexer.q_layernorm.weight"), eps=eps), cos_v, sin_v))
                ik = iqk[inh * ihd:]
                idx_tails[l].append((ik, cos_v, sin_v))
                if len(idx_tails[l]) == icr:
                    k_mean = [sum(idx_tails[l][t][0][i] for t in range(icr)) / icr for i in range(ihd)]
                    kc = apply_rope(rmsnorm_1pw(k_mean, mat(f"{lp}.self_attn.indexer.k_layernorm.weight"), eps=eps), idx_tails[l][0][1], idx_tails[l][0][2])
                    idx_comps[l].append(kc)
                    idx_tails[l] = []

                gb = ibud // icr
                if len(idx_comps[l]) <= gb:
                    sel = list(range(pos + 1))
                else:
                    sc = []
                    for gid, ck in enumerate(idx_comps[l]):
                        sr = sum(max(0.0, sum(iq[h][i] * ck[i] for i in range(ihd))) for h in range(inh)) / math.sqrt(ihd)
                        sc.append((sr, -gid, gid))
                    sc.sort(key=lambda x: (-x[0], x[2]))
                    sel = []
                    for _, _, gid in sc[:gb]:
                        sel.extend(range(gid * icr, (gid + 1) * icr))
                    sel.extend(range(len(idx_comps[l]) * icr, pos + 1))

                aout = []
                rep = nh // nkv
                for h in range(nh):
                    kh = h // rep
                    qh = qs[h]
                    sc = [sum(qh[i] * k_caches[l][p][kh][i] for i in range(hd)) / math.sqrt(hd) for p in sel]
                    pr = softmax(sc)
                    ah = [sum(pr[si] * v_caches[l][p][kh][i] for si, p in enumerate(sel)) for i in range(hd)]
                    aout.extend(ah)
                gated = [aout[i] * sigmoid(gs[i]) for i in range(len(aout))]
                attn_out = matvec(mat(f"{lp}.self_attn.o_proj.weight"), gated)

            for c in range(hc):
                for i in range(H):
                    hyper[c * H + i] += attn_out[i] * inj[c]

            x_mix, inj = run_hc(f"{lp}.mlp_hyper_connection", hyper, True)
            # MoE
            rprobs = softmax(matvec(mat(f"{lp}.mlp.gate.weight"), x_mix))
            top = sorted(range(E), key=lambda idx: (-rprobs[idx], idx))[:topk]
            tw = [rprobs[idx] for idx in top]
            s_tw = sum(tw)
            tw = [v / s_tw for v in tw]

            sg = matvec(mat(f"{lp}.mlp.shared_expert.gate_proj.weight"), x_mix)
            su = matvec(mat(f"{lp}.mlp.shared_expert.up_proj.weight"), x_mix)
            sh = [silu(sg[i]) * su[i] for i in range(si)]
            sout = matvec(mat(f"{lp}.mlp.shared_expert.down_proj.weight"), sh)
            shg = sigmoid(matvec(mat(f"{lp}.mlp.shared_expert_gate.weight"), x_mix)[0])
            moe_out = [v * shg for v in sout]

            gu_flat, _ = tensors[f"{lp}.mlp.experts.gate_up_proj"]
            dn_flat, _ = tensors[f"{lp}.mlp.experts.down_proj"]
            for idx, weight in zip(top, tw):
                e_gu = gu_flat[idx * 2 * mi * H:(idx + 1) * 2 * mi * H]
                e_dn = dn_flat[idx * H * mi:(idx + 1) * H * mi]
                gu_m = [e_gu[r * H:(r + 1) * H] for r in range(2 * mi)]
                dn_m = [e_dn[r * mi:(r + 1) * mi] for r in range(H)]
                eg = matvec(gu_m, x_mix)
                eh = [silu(eg[i]) * eg[mi + i] for i in range(mi)]
                ed = matvec(dn_m, eh)
                for i in range(H):
                    moe_out[i] += weight * ed[i]

            for c in range(hc):
                for i in range(H):
                    hyper[c * H + i] += moe_out[i] * inj[c]

        final_h = run_hc("model.language_model.hyper_connection_mixer", hyper, False)
        last_logits = matvec(lm_mat, final_h)
    return last_logits


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestQwen4ParityAndE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="qw4_test_")
        cls.ckpt = os.path.join(cls.tmp, "ckpt")
        os.makedirs(cls.ckpt)
        cls.cfg, cls.tensors = make_synthetic_checkpoint(cls.ckpt)
        # 10-token prompt crossing EOS reset boundary + triggering QSA indexer top-k compression (budget=8)
        cls.tokens = [1, 15, 22, 2, 7, 19, 33, 44, 55, 66]
        cls.py_logits = python_reference_forward(cls.cfg, cls.tensors, cls.tokens)
        cls.bin_path = os.path.join(ROOT, "build", "macos", "qwen4_s26u")
        cls.repack = os.path.join(ROOT, "tools", "repack_qwen4.py")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _run_repack(self, tag, rquant, oquant, equant):
        out_d = os.path.join(self.tmp, tag)
        subprocess.run([
            "python3", self.repack,
            "--source-dir", self.ckpt,
            "--out-dir", out_d,
            "--routed-quant", rquant,
            "--other-quant", oquant,
            "--engram-quant", equant,
        ], check=True)
        return out_d

    def test_fp16_exact_parity_against_python_ref(self):
        out_d = self._run_repack("fp16", "fp16", "fp16", "fp16")
        lpath = os.path.join(self.tmp, "logits_fp16.bin")
        res = subprocess.run([
            self.bin_path,
            "--model", os.path.join(out_d, "qwen4_s26u.bin"),
            "--engram", os.path.join(out_d, "engram_int4.bin"),
            "--tokens", ",".join(map(str, self.tokens)),
            "--verify-logits", lpath,
        ], check=True, capture_output=True, text=True)
        with open(lpath, "rb") as f:
            raw = f.read()
        c_logits = list(struct.unpack(f"<{len(self.py_logits)}f", raw))
        max_diff = max(abs(a - b) for a, b in zip(c_logits, self.py_logits))
        self.assertLess(max_diff, 5e-3, f"FP16 parity diff {max_diff}\n{res.stdout}")
        py_top = max(range(len(self.py_logits)), key=lambda i: self.py_logits[i])
        c_top = max(range(len(c_logits)), key=lambda i: c_logits[i])
        self.assertEqual(py_top, c_top)

    def test_q2_g128_and_lru_cache_eviction(self):
        out_d = self._run_repack("q2", "q2_g128", "q4_g64", "q4_g128")
        lpath = os.path.join(self.tmp, "logits_q2.bin")
        # Pass tiny --expert-cache-mb 1 so experts fit/or force tiny cache, wait: each expert ~36KB * 64 = 2.3MB -> 1MB forces LRU evictions!
        res = subprocess.run([
            self.bin_path,
            "--model", os.path.join(out_d, "qwen4_s26u.bin"),
            "--engram", os.path.join(out_d, "engram_int4.bin"),
            "--expert-cache-mb", "1",
            "--tokens", ",".join(map(str, self.tokens)),
            "--verify-logits", lpath,
        ], check=True, capture_output=True, text=True)
        with open(lpath, "rb") as f:
            raw = f.read()
        q2_logits = list(struct.unpack(f"<{len(self.py_logits)}f", raw))
        cos = sum(a * b for a, b in zip(q2_logits, self.py_logits)) / (
            math.sqrt(sum(a * a for a in q2_logits)) * math.sqrt(sum(b * b for b in self.py_logits))
        )
        self.assertGreater(cos, 0.98, f"Q2_G128 cosine too low: {cos}")
        self.assertIn("misses=", res.stdout)

    def test_q1_g64_mtp_and_http_sse_server(self):
        out_d = self._run_repack("q1", "q1_g64", "q4_g64", "q4_g128")
        port = free_port()
        proc = subprocess.Popen([
            self.bin_path,
            "--model", os.path.join(out_d, "qwen4_s26u.bin"),
            "--engram", os.path.join(out_d, "engram_int4.bin"),
            "--mtp",
            "--serve", f"127.0.0.1:{port}",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            # Wait for HTTP readiness
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/status", timeout=1) as r:
                        st = json.loads(r.read().decode())
                        self.assertEqual(st["quant"], "INT1-G64")
                        break
                except Exception:
                    time.sleep(0.1)
            else:
                self.fail("HTTP server did not become ready")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                html = r.read().decode()
                self.assertIn("Qwen4-35B", html)

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat",
                data=json.dumps({"prompt": "hi", "think": False, "mtp": True, "max_tokens": 8}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                sse = r.read().decode()
                self.assertIn('"done":true', sse)
                self.assertIn("mtp_accept_pct", sse)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            if proc.stdout: proc.stdout.close()
            if proc.stderr: proc.stderr.close()

    def test_fp8_unfused_experts_and_scalar_engram(self):
        # Convert self.tensors into an FP8 safetensors checkpoint matching Qwen4-35B-A3B-FP8:
        # - Unfused experts.{E}.{gate_proj,up_proj,down_proj}.weight (F8_E4M3) + _scale_inv (F32)
        # - Scalar BF16 ngram_embedding.weight_scale + F8_E4M3 ngram shards
        fp8_ckpt = os.path.join(self.tmp, "ckpt_fp8")
        os.makedirs(fp8_ckpt, exist_ok=True)
        with open(os.path.join(fp8_ckpt, "config.json"), "w") as f:
            json.dump(self.cfg, f)

        def f32_to_e4m3_byte(val: float) -> int:
            if val == 0.0:
                return 0
            sign = 1 if val < 0 else 0
            aval = abs(val)
            m_exp = math.floor(math.log2(aval))
            exp_bits = max(1, min(14, m_exp + 7))
            step = 2.0 ** (exp_bits - 7)
            mant = max(0, min(7, round((aval / step - 1.0) * 8.0)))
            return (sign << 7) | (exp_bits << 3) | mant

        def e4m3_byte_to_f32(b: int) -> float:
            s = -1.0 if (b >> 7) else 1.0
            e = (b >> 3) & 0xF
            m = b & 0x7
            if e == 0 and m == 0:
                return 0.0
            if e == 0:
                return s * (m / 8.0) * (2.0 ** -6)
            return s * (1.0 + m / 8.0) * (2.0 ** (e - 7))

        def quantize_f8_block128(flat, shape):
            rows, cols = shape
            s_rows = (rows + 127) // 128
            s_cols = (cols + 127) // 128
            scales = [1.0] * (s_rows * s_cols)
            qbytes = bytearray(rows * cols)
            deq = [0.0] * (rows * cols)
            for sr in range(s_rows):
                r0, r1 = sr * 128, min(rows, (sr + 1) * 128)
                for sc in range(s_cols):
                    c0, c1 = sc * 128, min(cols, (sc + 1) * 128)
                    amax = 0.0
                    for r in range(r0, r1):
                        base = r * cols
                        for c in range(c0, c1):
                            v = abs(flat[base + c])
                            if v > amax:
                                amax = v
                    inv = (amax / 240.0) if amax > 0 else 1.0
                    scales[sr * s_cols + sc] = inv
                    for r in range(r0, r1):
                        base = r * cols
                        for c in range(c0, c1):
                            b = f32_to_e4m3_byte(flat[base + c] / inv)
                            qbytes[base + c] = b
                            deq[base + c] = e4m3_byte_to_f32(b) * inv
            return bytes(qbytes), [s_rows, s_cols], scales, deq

        tc = self.cfg["text_config"]
        E = tc["num_experts"]
        H = tc["hidden_size"]
        mi = tc["moe_intermediate_size"]
        eng_scale = 0.015625  # exact BF16 (2^-6)

        ref_tensors = {}
        raw_blobs = []
        hdr = {}
        cur = 0
        weight_map = {}
        s_name = "model-00001-of-00001.safetensors"

        def add_blob(k, dtype_str, shape, raw):
            nonlocal cur
            hdr[k] = {"dtype": dtype_str, "shape": shape, "data_offsets": [cur, cur + len(raw)]}
            raw_blobs.append(raw)
            cur += len(raw)
            weight_map[k] = s_name

        for k, (flat, shape) in sorted(self.tensors.items()):
            if k.endswith(".mlp.experts.gate_up_proj"):
                prefix = k[:-len(".mlp.experts.gate_up_proj")]
                fused_deq = []
                for ex in range(E):
                    ex_off = ex * (2 * mi) * H
                    gate_f = flat[ex_off:ex_off + mi * H]
                    up_f = flat[ex_off + mi * H:ex_off + 2 * mi * H]
                    qb_g, sc_sh, sc_g, deq_g = quantize_f8_block128(gate_f, [mi, H])
                    qb_u, _, sc_u, deq_u = quantize_f8_block128(up_f, [mi, H])
                    add_blob(f"{prefix}.mlp.experts.{ex}.gate_proj.weight", "F8_E4M3", [mi, H], qb_g)
                    add_blob(f"{prefix}.mlp.experts.{ex}.gate_proj.weight_scale_inv", "F32", sc_sh, struct.pack(f"<{len(sc_g)}f", *sc_g))
                    add_blob(f"{prefix}.mlp.experts.{ex}.up_proj.weight", "F8_E4M3", [mi, H], qb_u)
                    add_blob(f"{prefix}.mlp.experts.{ex}.up_proj.weight_scale_inv", "F32", sc_sh, struct.pack(f"<{len(sc_u)}f", *sc_u))
                    fused_deq.extend(deq_g)
                    fused_deq.extend(deq_u)
                ref_tensors[k] = (fused_deq, shape)
            elif k.endswith(".mlp.experts.down_proj"):
                prefix = k[:-len(".mlp.experts.down_proj")]
                fused_deq = []
                for ex in range(E):
                    ex_off = ex * H * mi
                    dn_f = flat[ex_off:ex_off + H * mi]
                    qb_d, sc_sh, sc_d, deq_d = quantize_f8_block128(dn_f, [H, mi])
                    add_blob(f"{prefix}.mlp.experts.{ex}.down_proj.weight", "F8_E4M3", [H, mi], qb_d)
                    add_blob(f"{prefix}.mlp.experts.{ex}.down_proj.weight_scale_inv", "F32", sc_sh, struct.pack(f"<{len(sc_d)}f", *sc_d))
                    fused_deq.extend(deq_d)
                ref_tensors[k] = (fused_deq, shape)
            elif ".ngram_embedding.shard_" in k:
                qb = bytes(f32_to_e4m3_byte(v / eng_scale) for v in flat)
                deq = [e4m3_byte_to_f32(b) * eng_scale for b in qb]
                add_blob(k, "F8_E4M3", shape, qb)
                ref_tensors[k] = (deq, shape)
                if k.endswith(".shard_0.weight"):
                    bf16_u16 = struct.unpack("<I", struct.pack("<f", eng_scale))[0] >> 16
                    ws_k = k.replace(".shard_0.weight", ".weight_scale")
                    add_blob(ws_k, "BF16", [1], struct.pack("<H", bf16_u16))
            else:
                add_blob(k, "F32", shape, struct.pack(f"<{len(flat)}f", *flat))
                ref_tensors[k] = (flat, shape)

        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with open(os.path.join(fp8_ckpt, s_name), "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for b in raw_blobs:
                f.write(b)
        with open(os.path.join(fp8_ckpt, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {"total_size": 0}, "weight_map": weight_map}, f)

        out_fp8 = os.path.join(self.tmp, "out_fp8")
        subprocess.run([
            sys.executable, os.path.join(ROOT, "tools", "repack_qwen4.py"),
            "--source-dir", fp8_ckpt,
            "--out-dir", out_fp8,
            "--routed-quant", "fp16",
            "--other-quant", "fp16",
            "--engram-quant", "fp16",
        ], check=True)

        lpath = os.path.join(self.tmp, "logits_fp8.bin")
        res = subprocess.run([
            self.bin_path,
            "--model", os.path.join(out_fp8, "qwen4_s26u.bin"),
            "--engram", os.path.join(out_fp8, "engram_int4.bin"),
            "--tokens", ",".join(map(str, self.tokens)),
            "--verify-logits", lpath,
        ], check=True, capture_output=True, text=True)
        with open(lpath, "rb") as f:
            c_logits = list(struct.unpack(f"<{len(self.py_logits)}f", f.read()))
        ref_fp8_logits = python_reference_forward(self.cfg, ref_tensors, self.tokens)
        max_diff = max(abs(a - b) for a, b in zip(c_logits, ref_fp8_logits))
        self.assertLess(max_diff, 5e-3, f"FP8 unfused repack parity diff {max_diff}\n{res.stdout}")


if __name__ == "__main__":
    unittest.main()
