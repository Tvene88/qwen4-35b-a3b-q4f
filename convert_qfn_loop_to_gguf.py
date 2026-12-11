from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf


# These dimensions and tensor names identify the released qwen4_exp checkpoint.
# Reject unknown formats rather than silently ignoring trained modules.
SHA256 = "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602"
ATTN = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output"}
GDN = {"linear_attn.in_proj_qkv": "attn_qkv", "linear_attn.in_proj_z": "attn_gate",
       "linear_attn.in_proj_a": "ssm_alpha", "linear_attn.in_proj_b": "ssm_beta",
       "linear_attn.out_proj": "ssm_out"}
FFN = {"mlp.gate": "ffn_gate_inp", "mlp.shared_expert.down_proj": "ffn_down_shexp",
       "mlp.shared_expert.up_proj": "ffn_up_shexp", "mlp.shared_expert.gate_proj": "ffn_gate_shexp"}


def v_order(dim):
    return np.arange(48 * dim).reshape(16, 3, dim).transpose(1, 0, 2).ravel()


def convert(checkpoint, output, passes):
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected qwen4_exp checkpoint digest")
    with safe_open(checkpoint, framework="np") as adapter:
        unused = set(adapter.keys())
        def read(k):
            unused.discard(k)
            return adapter.get_tensor(k)

        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            target = Path(temp) / "overlay.gguf"
            w = gguf.GGUFWriter(target, "qwen4exp")
            w.add_string("general.type", "loop_adapter")
            w.add_uint32("loop.version", 1)
            w.add_uint32("loop.passes", passes)
            w.add_string("loop.source_sha256", SHA256)

            def add(key, array):
                w.add_tensor(key, np.ascontiguousarray(array, dtype=np.float32))

            def conditioned(prefix, base, p, rem, name=None):
                name = base if name is None else name
                return read(prefix+base) + read(prefix+name+"_pass")[p] + read(prefix+name+"_rem")[rem]

            def loras(start, virtual, p, rem):
                # Core 0 (physical layer 16) is a GDN layer; every fourth layer is QSA.
                for name, gg in {**(ATTN if virtual % 4 == 3 else GDN), **FFN}.items():
                    prefix = start + "." + name + "."
                    a, b = read(prefix+"lora_a"), read(prefix+"lora_b")
                    gate = np.ones(a.shape[0], np.float32)
                    if p is not None:
                        gate = gate + read(prefix+"pass_delta")[p] + read(prefix+"rem_delta")[rem]
                    b = b * (gate * (32 / a.shape[0]))
                    # This is the same V-head permutation used to convert QFN-C's base GGUF.
                    if gg == "attn_qkv":
                        b = np.concatenate([b[:4096],b[4096:][v_order(128)]])
                    elif gg == "attn_gate":
                        b = b[v_order(128)]
                    elif gg in ("ssm_beta","ssm_alpha"):
                        b = b[v_order(1)]
                    elif gg == "ssm_out":
                        a = a[:,v_order(128)]
                    add(f"l.{virtual}.{gg}.a", a)
                    add(f"l.{virtual}.{gg}.b", b)

            for pass_no in range(1, passes):
                p, rem = pass_no - 1, passes - 1 - pass_no
                first = 16 + pass_no * 16
                src = "workspace_entry."
                for key, short in [("norm_s.weight","ns"),("norm_a.weight","na"),
                                   ("entry_a","a"),("entry_b","b")]:
                    add(f"e.{first}.{short}",read(src+key))
                add(f"e.{first}.gs", np.tanh(conditioned(src,"g_state_base",p,rem,"g_state")))
                add(f"e.{first}.gm", conditioned(src,"g_mix_base",p,rem,"g_mix"))
                for i in range(16):
                    v = first + i
                    src = f"core_steps.{i}.mixer."
                    for key, short in [("norm.weight","n"),("mix_a","a"),("mix_b","b")]:
                        add(f"m.{v}.{short}", read(src+key))
                    add(f"m.{v}.g", conditioned(src,"gamma",p,rem))
                    add(f"m.{v}.dk", conditioned(src,"delta_kappa",p,rem,"dkappa"))
                    loras(f"core_steps.{i}.layer",v,p,rem)
            for i in range(8):
                loras(f"coda.{i}",16 + 16*passes+i,None,None)
            for lid in (25,35,45):
                for key, short in [("norm.weight","n"),("proj_a","a"),("proj_b","b")]:
                    add(f"d.{lid}.{short}",read(f"dflash_bridges.layer_{lid}.{key}"))
            if unused:
                raise ValueError("Unmapped trained tensors: " + ", ".join(sorted(unused)))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            os.replace(target, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Convert the pinned Looped-Qwen3.8-Flash-Next checkpoint to an auxiliary QFN-C GGUF.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--passes", type=int, choices=[2,3], required=True)
    args = p.parse_args()
    convert(args.checkpoint, args.output, args.passes)

