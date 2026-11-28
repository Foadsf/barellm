#!/usr/bin/env python3
import argparse, json, os, struct
import numpy as np

BLLM_MAGIC, BLLM_VERSION, BLOCK = 0x4D4C4C42, 1, 32
BTOK_MAGIC, BTOK_VERSION = 0x4B4F5442, 1
FLAG_QK_NORM, FLAG_TIE_EMB = 1, 2

def pad64(f) -> int:
    pos = f.tell()
    rem = pos % 64
    if rem:
        f.write(b"\x00" * (64 - rem))
    return f.tell()

def gpt2_unicode_to_byte():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

class SafetensorsReader:
    def __init__(self, model_dir: str):
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            shard_names = sorted(set(wmap.values()))
        else:
            shard_names = ["model.safetensors"]
        self.index = {}
        for sname in shard_names:
            spath = os.path.join(model_dir, sname)
            with open(spath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            data_base = 8 + hlen
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (spath, data_base, meta["dtype"], meta["shape"], meta["data_offsets"])

    def has(self, name: str) -> bool:
        return name in self.index

    def get_f32(self, name: str) -> np.ndarray:
        spath, base, dtype, shape, (s0, s1) = self.index[name]
        with open(spath, "rb") as f:
            f.seek(base + s0)
            raw = f.read(s1 - s0)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        else:
            raise ValueError(f"Unsupported dtype {dtype} for {name}")
        return arr.reshape(shape)

def write_f32(f, arr: np.ndarray):
    pad64(f)
    f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    pad64(f)

def write_soa_q8(f, mat: np.ndarray):
    rows, cols = mat.shape
    assert cols % BLOCK == 0, f"cols={cols} not divisible by {BLOCK}"
    m = mat.astype(np.float32, copy=False).reshape(rows, cols // BLOCK, BLOCK)
    amax = np.max(np.abs(m), axis=-1)
    scales = (amax / 127.0).astype("<f4")
    inv = np.where(amax > 0.0, 127.0 / amax, 0.0)[..., None]
    q = np.clip(np.trunc(m * inv + np.where(m >= 0.0, 0.5, -0.5)), -127, 127).astype(np.int8)
    pad64(f)
    f.write(np.ascontiguousarray(q).tobytes())
    pad64(f)
    f.write(np.ascontiguousarray(scales).tobytes())
    pad64(f)

def build_btok_blob(model_dir: str, vocab_size: int, cfg: dict) -> bytes:
    tok_path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(tok_path):
        return b""
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    u2b = gpt2_unicode_to_byte()
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens", [])
    added_by_id = {int(a["id"]): a for a in added}

    tok_bytes = [b""] * vocab_size
    for s, tid in vocab.items():
        if 0 <= tid < vocab_size:
            tok_bytes[tid] = bytes(u2b[ch] for ch in s)

    special_ids = []
    for tid, a in added_by_id.items():
        if 0 <= tid < vocab_size:
            tok_bytes[tid] = a["content"].encode("utf-8")
            if a.get("special", False) or a["content"].startswith("<|"):
                special_ids.append(tid)
    special_ids.sort(key=lambda tid: len(tok_bytes[tid]), reverse=True)

    byte_to_id = [0] * 256
    for tid in range(vocab_size):
        if len(tok_bytes[tid]) == 1 and tid not in added_by_id:
            byte_to_id[tok_bytes[tid][0]] = tid

    merges_out = []
    for entry in tj["model"].get("merges", []):
        a, b = entry.split(" ") if isinstance(entry, str) else (entry[0], entry[1])
        ia, ib, im = vocab.get(a), vocab.get(b), vocab.get(a + b)
        if ia is not None and ib is not None and im is not None:
            merges_out.append((ia, ib, im))

    pool = bytearray()
    offs, lens = [], []
    for tb in tok_bytes:
        offs.append(len(pool))
        lens.append(len(tb))
        pool.extend(tb)

    bos_id = cfg.get("bos_token_id")
    eos_id = cfg.get("eos_token_id", 151645)
    if isinstance(eos_id, list):
        eos_id = eos_id[0]
    bos_u32 = 0xFFFFFFFF if bos_id is None else int(bos_id)
    eos_u32 = 0xFFFFFFFF if eos_id is None else int(eos_id)

    out = bytearray()
    out.extend(struct.pack("<8I", BTOK_MAGIC, BTOK_VERSION, vocab_size,
                           len(merges_out), len(special_ids), len(pool), bos_u32, eos_u32))
    out.extend(struct.pack("<256I", *byte_to_id))
    out.extend(struct.pack(f"<{vocab_size}I", *offs))
    out.extend(struct.pack(f"<{vocab_size}I", *lens))
    for ia, ib, im in merges_out:
        out.extend(struct.pack("<3I", ia, ib, im))
    if special_ids:
        out.extend(struct.pack(f"<{len(special_ids)}I", *special_ids))
    out.extend(pool)
    return bytes(out)

def main():
    ap = argparse.ArgumentParser(description="Convert HuggingFace Qwen3 safetensors to BareLLM .bllm")
    ap.add_argument("model_dir", help="Directory containing config.json, model.safetensors, tokenizer.json")
    ap.add_argument("out_bllm", help="Output .bllm file path")
    ap.add_argument("--max-seq", type=int, default=2048, help="KV cache max sequence length")
    args = ap.parse_args()

    with open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    st = SafetensorsReader(args.model_dir)
    dim        = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers   = int(cfg["num_hidden_layers"])
    n_heads    = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim   = int(cfg.get("head_dim", dim // n_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_eps    = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1000000.0))

    has_qk_norm = st.has("model.layers.0.self_attn.q_norm.weight")
    tie_emb     = bool(cfg.get("tie_word_embeddings", not st.has("lm_head.weight")))
    flags = (FLAG_QK_NORM if has_qk_norm else 0) | (FLAG_TIE_EMB if tie_emb else 0)

    print(f"Exporting Qwen3: dim={dim} hidden={hidden_dim} layers={n_layers} "
          f"heads={n_heads}/{n_kv_heads} hd={head_dim} vocab={vocab_size} "
          f"qk_norm={has_qk_norm} tie={tie_emb}")

    with open(args.out_bllm, "wb") as f:
        f.write(b"\x00" * 64)
        write_soa_q8(f, st.get_f32("model.embed_tokens.weight"))

        for l in range(n_layers):
            p = f"model.layers.{l}"
            write_f32(f, st.get_f32(f"{p}.input_layernorm.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.self_attn.q_proj.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.self_attn.k_proj.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.self_attn.v_proj.weight"))
            if has_qk_norm:
                write_f32(f, st.get_f32(f"{p}.self_attn.q_norm.weight"))
                write_f32(f, st.get_f32(f"{p}.self_attn.k_norm.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.self_attn.o_proj.weight"))
            write_f32(f, st.get_f32(f"{p}.post_attention_layernorm.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.mlp.gate_proj.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.mlp.up_proj.weight"))
            write_soa_q8(f, st.get_f32(f"{p}.mlp.down_proj.weight"))
            print(f"  layer {l + 1}/{n_layers} written", end="\r", flush=True)
        print()

        write_f32(f, st.get_f32("model.norm.weight"))
        if not tie_emb:
            write_soa_q8(f, st.get_f32("lm_head.weight"))

        btok = build_btok_blob(args.model_dir, vocab_size, cfg)
        tok_off, tok_len = 0, 0
        if btok:
            tok_off = pad64(f)
            f.write(btok)
            tok_len = len(btok)
            pad64(f)
            print(f"  embedded BTOK tokenizer: {tok_len / 1024:.1f} KiB at offset {tok_off}")

        total_bytes = f.tell()
        f.seek(0)
        f.write(struct.pack(
            "<11I2fQI", BLLM_MAGIC, BLLM_VERSION, dim, hidden_dim, n_layers,
            n_heads, n_kv_heads, head_dim, vocab_size, args.max_seq, flags,
            rms_eps, rope_theta, tok_off, tok_len
        ))
    print(f"Wrote {args.out_bllm} ({total_bytes / (1024 * 1024):.2f} MiB)")

if __name__ == "__main__":
    main()
