#!/usr/bin/env python3
import os, struct, subprocess, sys
import numpy as np

MAGIC, VERSION, BLOCK = 0x4D4C4C42, 1, 32
BTOK_MAGIC, BTOK_VERSION = 0x4B4F5442, 1
FLAG_QK_NORM, FLAG_TIE_EMB = 1, 2

def pad64(buf: bytearray) -> None:
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))

def quantize_soa_q8(mat: np.ndarray):
    rows, cols = mat.shape
    assert cols % BLOCK == 0
    m = mat.astype(np.float32).reshape(rows, cols // BLOCK, BLOCK)
    amax = np.max(np.abs(m), axis=-1)
    scales = amax / 127.0
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0)[..., None]
    q = np.clip(np.trunc(m * inv + np.where(m >= 0, 0.5, -0.5)), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), scales.astype(np.float32)

def append_f32(buf: bytearray, arr: np.ndarray) -> None:
    pad64(buf)
    buf.extend(arr.astype("<f4").tobytes())
    pad64(buf)

def append_q8(buf: bytearray, mat: np.ndarray) -> None:
    q, s = quantize_soa_q8(mat)
    pad64(buf)
    buf.extend(q.tobytes())
    pad64(buf)
    buf.extend(s.astype("<f4").tobytes())
    pad64(buf)

def build_tiny_btok(vocab_size: int) -> bytes:
    # 0..255 = single bytes; 256.. = merged tokens; 510,511 = special tokens
    toks = [bytes([b]) for b in range(256)] + [b""] * (vocab_size - 256)
    byte_to_id = list(range(256))
    merges = []
    # Build merges for "Bare", "LLM", " C99"
    def add_merge(tid, a, b):
        toks[tid] = toks[a] + toks[b]
        merges.append((a, b, tid))
    add_merge(256, ord('B'), ord('a'))
    add_merge(257, 256, ord('r'))
    add_merge(258, 257, ord('e'))          # "Bare"
    add_merge(259, ord('L'), ord('L'))
    add_merge(260, 259, ord('M'))          # "LLM"
    add_merge(261, 258, 260)               # "BareLLM"
    toks[510] = b"<|im_start|>"
    toks[511] = b"<|im_end|>"
    specials = [510, 511]

    pool = bytearray()
    offs, lens = [], []
    for tb in toks:
        offs.append(len(pool))
        lens.append(len(tb))
        pool.extend(tb)

    out = bytearray()
    out.extend(struct.pack("<8I", BTOK_MAGIC, BTOK_VERSION, vocab_size,
                           len(merges), len(specials), len(pool), 510, 511))
    out.extend(struct.pack("<256I", *byte_to_id))
    out.extend(struct.pack(f"<{vocab_size}I", *offs))
    out.extend(struct.pack(f"<{vocab_size}I", *lens))
    for a, b, m in merges:
        out.extend(struct.pack("<3I", a, b, m))
    out.extend(struct.pack(f"<{len(specials)}I", *specials))
    out.extend(pool)
    return bytes(out)

def rmsnorm_np(x, g, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * g

def rope_neox_np(x, pos, theta):
    half = x.shape[-1] // 2
    inv_freq = np.exp(-(2.0 * np.arange(half, dtype=np.float32) / x.shape[-1]) * np.log(theta))
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)

def build_and_verify(bin_path="./barellm", out_bllm="tiny_qwen3.bllm"):
    rng = np.random.default_rng(42)
    cfg = dict(dim=128, hidden_dim=256, n_layers=2, n_heads=4, n_kv_heads=2,
               head_dim=64, vocab_size=512, max_seq_len=64,
               flags=FLAG_QK_NORM | FLAG_TIE_EMB, rms_eps=1e-6, rope_theta=1e6)
    q_dim = cfg["n_heads"] * cfg["head_dim"]
    kv_dim = cfg["n_kv_heads"] * cfg["head_dim"]

    w = {"tok_emb": (rng.standard_normal((cfg["vocab_size"], cfg["dim"])) * 0.08).astype(np.float32),
         "layers": [],
         "rms_final": (1.0 + 0.1 * rng.standard_normal(cfg["dim"])).astype(np.float32)}
    for _ in range(cfg["n_layers"]):
        w["layers"].append({
            "rms_att": (1.0 + 0.1 * rng.standard_normal(cfg["dim"])).astype(np.float32),
            "wq": (rng.standard_normal((q_dim, cfg["dim"])) * 0.08).astype(np.float32),
            "wk": (rng.standard_normal((kv_dim, cfg["dim"])) * 0.08).astype(np.float32),
            "wv": (rng.standard_normal((kv_dim, cfg["dim"])) * 0.08).astype(np.float32),
            "q_norm": (1.0 + 0.1 * rng.standard_normal(cfg["head_dim"])).astype(np.float32),
            "k_norm": (1.0 + 0.1 * rng.standard_normal(cfg["head_dim"])).astype(np.float32),
            "wo": (rng.standard_normal((cfg["dim"], q_dim)) * 0.08).astype(np.float32),
            "rms_ffn": (1.0 + 0.1 * rng.standard_normal(cfg["dim"])).astype(np.float32),
            "w_gate": (rng.standard_normal((cfg["hidden_dim"], cfg["dim"])) * 0.08).astype(np.float32),
            "w_up": (rng.standard_normal((cfg["hidden_dim"], cfg["dim"])) * 0.08).astype(np.float32),
            "w_down": (rng.standard_normal((cfg["dim"], cfg["hidden_dim"])) * 0.08).astype(np.float32),
        })

    buf = bytearray(64)
    append_q8(buf, w["tok_emb"])
    for lw in w["layers"]:
        append_f32(buf, lw["rms_att"])
        append_q8(buf, lw["wq"]); append_q8(buf, lw["wk"]); append_q8(buf, lw["wv"])
        append_f32(buf, lw["q_norm"]); append_f32(buf, lw["k_norm"])
        append_q8(buf, lw["wo"])
        append_f32(buf, lw["rms_ffn"])
        append_q8(buf, lw["w_gate"]); append_q8(buf, lw["w_up"]); append_q8(buf, lw["w_down"])
    append_f32(buf, w["rms_final"])

    btok = build_tiny_btok(cfg["vocab_size"])
    pad64(buf)
    tok_off = len(buf)
    buf.extend(btok)
    pad64(buf)

    buf[0:64] = struct.pack(
        "<11I2fQI", MAGIC, VERSION, cfg["dim"], cfg["hidden_dim"], cfg["n_layers"],
        cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"], cfg["vocab_size"],
        cfg["max_seq_len"], cfg["flags"], cfg["rms_eps"], cfg["rope_theta"],
        tok_off, len(btok)
    )
    with open(out_bllm, "wb") as f:
        f.write(buf)

    k_cache = [np.zeros((cfg["max_seq_len"], cfg["n_kv_heads"], cfg["head_dim"]), np.float32) for _ in range(cfg["n_layers"])]
    v_cache = [np.zeros((cfg["max_seq_len"], cfg["n_kv_heads"], cfg["head_dim"]), np.float32) for _ in range(cfg["n_layers"])]
    tok, ref_tokens, ref_logits0 = 1, [], None
    kv_mul = cfg["n_heads"] // cfg["n_kv_heads"]

    for pos in range(16):
        x = w["tok_emb"][tok].copy()
        for l, lw in enumerate(w["layers"]):
            xb = rmsnorm_np(x, lw["rms_att"], cfg["rms_eps"])
            q = (lw["wq"] @ xb).reshape(cfg["n_heads"], cfg["head_dim"])
            k = (lw["wk"] @ xb).reshape(cfg["n_kv_heads"], cfg["head_dim"])
            v = (lw["wv"] @ xb).reshape(cfg["n_kv_heads"], cfg["head_dim"])
            q = rope_neox_np(rmsnorm_np(q, lw["q_norm"], cfg["rms_eps"]), pos, cfg["rope_theta"])
            k = rope_neox_np(rmsnorm_np(k, lw["k_norm"], cfg["rms_eps"]), pos, cfg["rope_theta"])
            k_cache[l][pos], v_cache[l][pos] = k, v
            att_out = np.zeros_like(q)
            for h in range(cfg["n_heads"]):
                kvh = h // kv_mul
                scores = (k_cache[l][:pos+1, kvh] @ q[h]) / np.sqrt(cfg["head_dim"])
                e = np.exp(scores - np.max(scores))
                att_out[h] = (e / np.sum(e)) @ v_cache[l][:pos+1, kvh]
            x = x + (lw["wo"] @ att_out.reshape(-1))
            xb = rmsnorm_np(x, lw["rms_ffn"], cfg["rms_eps"])
            g = lw["w_gate"] @ xb
            u = lw["w_up"] @ xb
            hb = (g / (1.0 + np.exp(-g))) * u
            x = x + (lw["w_down"] @ hb)
        logits = w["tok_emb"] @ rmsnorm_np(x, w["rms_final"], cfg["rms_eps"])
        if pos == 0:
            ref_logits0 = logits
        tok = int(np.argmax(logits))
        ref_tokens.append(tok)

    out1 = subprocess.check_output([bin_path, "--model", out_bllm, "--steps", "16",
                                    "--threads", "1", "--dump-logits", "logits_t1.f32"], text=True)
    out4 = subprocess.check_output([bin_path, "--model", out_bllm, "--steps", "16",
                                    "--threads", "4"], text=True)
    t1 = [int(x) for x in out1.splitlines()[0].split(":")[1].split()]
    t4 = [int(x) for x in out4.splitlines()[0].split(":")[1].split()]
    c_logits = np.fromfile("logits_t1.f32", dtype="<f4")
    cos = float(np.dot(ref_logits0, c_logits) / (np.linalg.norm(ref_logits0) * np.linalg.norm(c_logits)))

    # BPE tokenizer roundtrip & merge check
    sample = "<|im_start|>BareLLM C99!<|im_end|>"
    rt = subprocess.check_output([bin_path, "--model", out_bllm, "--tok-roundtrip",
                                  "--prompt", sample], text=True).splitlines()
    tok_ids = [int(x) for x in rt[0].split(":")[1].split()]
    decoded = rt[1].split(":", 1)[1]

    print(f"FP32 ref tokens : {ref_tokens}")
    print(f"C99  t=1 tokens : {t1}")
    print(f"C99  t=4 tokens : {t4}")
    print(f"Logit cosine    : {cos:.6f}")
    print(f"BTOK encode IDs : {tok_ids}")
    print(f"BTOK roundtrip  : {decoded!r}")

    assert t1 == t4, "FAIL: thread count changed greedy output!"
    assert t1 == ref_tokens, "FAIL: greedy rollout diverged from FP32 reference!"
    assert cos >= 0.9995, f"FAIL: cosine {cos:.6f} < 0.9995"
    assert tok_ids[0] == 510 and tok_ids[1] == 261 and tok_ids[-1] == 511, f"FAIL: BPE merge rank mismatch: {tok_ids}"
    assert decoded == sample, f"FAIL: BTOK roundtrip mismatch: {decoded!r} != {sample!r}"
    print("VER-02 PASS: Bit-exact across threads, cosine >= 0.9995 vs FP32, and BTOK BPE exact.")

if __name__ == "__main__":
    build_and_verify(sys.argv[1] if len(sys.argv) > 1 else "./barellm")
