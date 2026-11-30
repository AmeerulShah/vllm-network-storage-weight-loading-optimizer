"""Shape-faithful checkpoint layouts generated from public model configs.

A workload is an ordered list of tensors (name, shape, dtype) split into
shards the way Hugging Face checkpoints are. No real weights are used or
redistributed: names, shapes, dtypes and ordering come from each model's
public ``config.json`` (source URL kept with the spec); bytes are
deterministic pseudo-random data. Large models are truncated by whole
layers (or, for DeepSeek-V3, by experts) so every individual tensor keeps
its real size.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = "BF16"

    @property
    def nbytes(self) -> int:
        n = DTYPE_BYTES[self.dtype]
        for d in self.shape:
            n *= d
        return n


@dataclass
class Workload:
    name: str
    description: str
    source: str
    tensors: list[TensorSpec]
    shard_bytes: int = 5 * 10**9  # Hugging Face default max_shard_size="5GB"
    truncation: str = "none"
    tags: list[str] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    def shards(self) -> list[list[TensorSpec]]:
        out: list[list[TensorSpec]] = [[]]
        size = 0
        for t in self.tensors:
            if out[-1] and size + t.nbytes > self.shard_bytes:
                out.append([])
                size = 0
            out[-1].append(t)
            size += t.nbytes
        return out

    def summary(self) -> dict:
        sizes = sorted(t.nbytes for t in self.tensors)
        return {
            "name": self.name,
            "tensors": len(self.tensors),
            "bytes": self.nbytes,
            "shards": len(self.shards()),
            "median_tensor_bytes": sizes[len(sizes) // 2],
            "max_tensor_bytes": sizes[-1],
            "truncation": self.truncation,
            "source": self.source,
        }


# --------------------------------------------------------------------------
# Architectures


def _dense_layer(i, h, inter, n_heads, n_kv, head_dim, qk_norm=False):
    p = f"model.layers.{i}"
    t = [
        TensorSpec(f"{p}.input_layernorm.weight", (h,)),
        TensorSpec(f"{p}.mlp.down_proj.weight", (h, inter)),
        TensorSpec(f"{p}.mlp.gate_proj.weight", (inter, h)),
        TensorSpec(f"{p}.mlp.up_proj.weight", (inter, h)),
        TensorSpec(f"{p}.post_attention_layernorm.weight", (h,)),
        TensorSpec(f"{p}.self_attn.k_proj.weight", (n_kv * head_dim, h)),
        TensorSpec(f"{p}.self_attn.o_proj.weight", (h, n_heads * head_dim)),
        TensorSpec(f"{p}.self_attn.q_proj.weight", (n_heads * head_dim, h)),
        TensorSpec(f"{p}.self_attn.v_proj.weight", (n_kv * head_dim, h)),
    ]
    if qk_norm:
        t += [
            TensorSpec(f"{p}.self_attn.k_norm.weight", (head_dim,)),
            TensorSpec(f"{p}.self_attn.q_norm.weight", (head_dim,)),
        ]
    return t


def dense(name, *, h, inter, layers, n_heads, n_kv, head_dim, vocab, tied,
          qk_norm=False, keep_layers=None, source="", description=""):
    n = layers if keep_layers is None else keep_layers
    t = [TensorSpec("model.embed_tokens.weight", (vocab, h))]
    for i in range(n):
        t += _dense_layer(i, h, inter, n_heads, n_kv, head_dim, qk_norm)
    t.append(TensorSpec("model.norm.weight", (h,)))
    if not tied:
        t.append(TensorSpec("lm_head.weight", (vocab, h)))
    trunc = "none" if n == layers else f"{n} of {layers} layers (no embeddings/head)"
    if n != layers:
        # A truncated slice keeps only transformer layers so that every
        # tensor in it has the size of the deep part of the real model.
        t = [x for x in t if x.name.startswith("model.layers.")]
    return Workload(name, description, source, t, truncation=trunc)


def qwen3_moe(name, *, h, moe_inter, experts, layers, n_heads, n_kv, head_dim,
              vocab, keep_layers, source="", description=""):
    t: list[TensorSpec] = []
    for i in range(keep_layers):
        p = f"model.layers.{i}"
        t.append(TensorSpec(f"{p}.input_layernorm.weight", (h,)))
        for e in range(experts):
            q = f"{p}.mlp.experts.{e}"
            t += [
                TensorSpec(f"{q}.down_proj.weight", (h, moe_inter)),
                TensorSpec(f"{q}.gate_proj.weight", (moe_inter, h)),
                TensorSpec(f"{q}.up_proj.weight", (moe_inter, h)),
            ]
        t += [
            TensorSpec(f"{p}.mlp.gate.weight", (experts, h)),
            TensorSpec(f"{p}.post_attention_layernorm.weight", (h,)),
            TensorSpec(f"{p}.self_attn.k_norm.weight", (head_dim,)),
            TensorSpec(f"{p}.self_attn.k_proj.weight", (n_kv * head_dim, h)),
            TensorSpec(f"{p}.self_attn.o_proj.weight", (h, n_heads * head_dim)),
            TensorSpec(f"{p}.self_attn.q_norm.weight", (head_dim,)),
            TensorSpec(f"{p}.self_attn.q_proj.weight", (n_heads * head_dim, h)),
            TensorSpec(f"{p}.self_attn.v_proj.weight", (n_kv * head_dim, h)),
        ]
    return Workload(name, description, source, t,
                    truncation=f"{keep_layers} of {layers} layers (no embeddings/head)")


def _fp8(name, out_f, in_f, block=128):
    sb = (-(-out_f // block), -(-in_f // block))
    return [TensorSpec(name, (out_f, in_f), "F8_E4M3"),
            TensorSpec(name + "_scale_inv", sb, "F32")]


def deepseek_v3(name, *, keep_experts, source="", description=""):
    # One MoE layer (layer index 3, the first MoE layer) of DeepSeek-V3.
    h, heads, q_lora, kv_lora, rope, nope, vdim, moe_inter, n_exp = (
        7168, 128, 1536, 512, 64, 128, 128, 2048, 256)
    p = "model.layers.3"
    t = [TensorSpec(f"{p}.input_layernorm.weight", (h,))]
    for e in range(keep_experts):
        q = f"{p}.mlp.experts.{e}"
        t += _fp8(f"{q}.down_proj.weight", h, moe_inter)
        t += _fp8(f"{q}.gate_proj.weight", moe_inter, h)
        t += _fp8(f"{q}.up_proj.weight", moe_inter, h)
    t += [TensorSpec(f"{p}.mlp.gate.e_score_correction_bias", (n_exp,), "F32"),
          TensorSpec(f"{p}.mlp.gate.weight", (n_exp, h))]
    q = f"{p}.mlp.shared_experts"
    t += _fp8(f"{q}.down_proj.weight", h, moe_inter)
    t += _fp8(f"{q}.gate_proj.weight", moe_inter, h)
    t += _fp8(f"{q}.up_proj.weight", moe_inter, h)
    t.append(TensorSpec(f"{p}.post_attention_layernorm.weight", (h,)))
    a = f"{p}.self_attn"
    t += [TensorSpec(f"{a}.kv_a_layernorm.weight", (kv_lora,))]
    t += _fp8(f"{a}.kv_a_proj_with_mqa.weight", kv_lora + rope, h)
    t += _fp8(f"{a}.kv_b_proj.weight", heads * (nope + vdim), kv_lora)
    t += _fp8(f"{a}.o_proj.weight", h, heads * vdim)
    t += [TensorSpec(f"{a}.q_a_layernorm.weight", (q_lora,))]
    t += _fp8(f"{a}.q_a_proj.weight", q_lora, h)
    t += _fp8(f"{a}.q_b_proj.weight", heads * (nope + rope), q_lora)
    return Workload(name, description, source, t,
                    truncation=f"1 of 58 MoE layers; {keep_experts} of {n_exp} routed experts")


def sweep(tensor_bytes: int, total_bytes: int = 1 << 30) -> Workload:
    n = max(1, total_bytes // tensor_bytes)
    elems = tensor_bytes // 2
    t = [TensorSpec(f"sweep.{i:06d}.weight", (elems,)) for i in range(n)]
    label = _human(tensor_bytes)
    return Workload(f"sweep-{label}", f"{n} BF16 tensors of {label} (1 GiB total)",
                    "synthetic", t, tags=["sweep"])


def _human(n: int) -> str:
    for unit, s in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= s and n % s == 0:
            return f"{n // s}{unit}"
    return f"{n}B"


HF = "https://huggingface.co/{}/blob/main/config.json"

REGISTRY: dict[str, Workload] = {}


def _reg(w: Workload):
    REGISTRY[w.name] = w


_reg(dense("qwen3-0.6b", h=1024, inter=3072, layers=28, n_heads=16, n_kv=8,
           head_dim=128, vocab=151936, tied=True, qk_norm=True,
           source=HF.format("Qwen/Qwen3-0.6B"),
           description="Qwen3-0.6B, complete model (small dense, tied embeddings)"))
_reg(dense("llama3.2-1b", h=2048, inter=8192, layers=16, n_heads=32, n_kv=8,
           head_dim=64, vocab=128256, tied=True,
           source=HF.format("meta-llama/Llama-3.2-1B"),
           description="Llama-3.2-1B, complete model (dense, 33 MiB MLP tensors)"))
_reg(dense("llama3.1-70b-L1", h=8192, inter=28672, layers=80, n_heads=64, n_kv=8,
           head_dim=128, vocab=128256, tied=False, keep_layers=1,
           source=HF.format("meta-llama/Llama-3.1-70B"),
           description="Llama-3.1-70B, one transformer layer (448 MiB MLP tensors)"))
_reg(qwen3_moe("qwen3-30b-a3b-L2", h=2048, moe_inter=768, experts=128, layers=48,
               n_heads=32, n_kv=4, head_dim=128, vocab=151936, keep_layers=2,
               source=HF.format("Qwen/Qwen3-30B-A3B"),
               description="Qwen3-30B-A3B, two MoE layers (768 x 3 MiB expert tensors)"))
_reg(deepseek_v3("deepseek-v3-fp8-L1E48", keep_experts=48,
                 source=HF.format("deepseek-ai/DeepSeek-V3"),
                 description="DeepSeek-V3 FP8, one MoE layer, 48 of 256 experts, with block scales"))
for _b in (64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20):
    _reg(sweep(_b))


def get(name: str) -> Workload:
    if "@" in name:  # e.g. "qwen3-30b-a3b-L3@1.2G": same tensors, different shard size
        base, shard = name.split("@", 1)
        w = get(base)
        mult = {"M": 10**6, "G": 10**9}
        w.shard_bytes = int(float(shard[:-1]) * mult[shard[-1].upper()])
        w.name = name
        w.truncation += f"; {shard} shards"
        return w
    if name.startswith("qwen3-30b-a3b-L") and name not in REGISTRY:
        k = int(name.rsplit("L", 1)[1])
        return qwen3_moe(name, h=2048, moe_inter=768, experts=128, layers=48, n_heads=32,
                         n_kv=4, head_dim=128, vocab=151936, keep_layers=k,
                         source=HF.format("Qwen/Qwen3-30B-A3B"),
                         description=f"Qwen3-30B-A3B, {k} MoE layers")
    if name.startswith("qwen3-next-80b-L") and name not in REGISTRY:
        k = int(name.rsplit("L", 1)[1])
        # Expert shapes of Qwen3-Next-80B-A3B (512 experts, 512-wide, 99% of its tensors);
        # its hybrid attention is approximated by standard attention of the same width.
        return qwen3_moe(name, h=2048, moe_inter=512, experts=512, layers=48, n_heads=16,
                         n_kv=2, head_dim=256, vocab=151936, keep_layers=k,
                         source=HF.format("Qwen/Qwen3-Next-80B-A3B-Instruct"),
                         description=f"Qwen3-Next-80B-A3B expert shapes, {k} MoE layers")
    if name.startswith("llama3.1-70b-L") and name not in REGISTRY:
        k = int(name.rsplit("L", 1)[1])
        return dense(name, h=8192, inter=28672, layers=80, n_heads=64, n_kv=8, head_dim=128,
                     vocab=128256, tied=False, keep_layers=k,
                     source=HF.format("meta-llama/Llama-3.1-70B"),
                     description=f"Llama-3.1-70B, {k} transformer layers")
    try:
        return REGISTRY[name]
    except KeyError:
        raise SystemExit(f"unknown workload {name!r}; try `wload list`") from None
