"""Compare GGUF and native GGML execution to the pinned upstream PyTorch inference code."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.torch import load_file
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf


def run(args):
    sys.path.insert(0, str(args.strata / "vllm_looped_qwen38"))
    from vllm_looped_qwen38.layers import HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer, fold_lora_pair
    ck = load_file(args.checkpoint)
    rng = torch.Generator().manual_seed(8120)
    scale = torch.tensor([0.1, 1., 3.5, 0.3]).view(1,4,1)
    anchor = (torch.randn((3,4,2560),generator=rng)*scale).reshape(3,-1)
    prev = (torch.randn((3,4,2560),generator=rng)*scale.flip(1)).reshape(3,-1)
    torch.set_num_threads(4)
    # Compute the V permutation independently by the original (K-group, V-within-group)
    # indices: the native GGUF output space is (V-within-group, K-group, channel).
    indices = {n: torch.tensor([((k*3+v)*n+j) for v in range(3) for k in range(16) for j in range(n)]) for n in (1,128)}
    mapping = dict(attn_qkv="linear_attn.in_proj_qkv",attn_gate="linear_attn.in_proj_z",
                   ssm_alpha="linear_attn.in_proj_a",ssm_beta="linear_attn.in_proj_b",
                   ssm_out="linear_attn.out_proj",attn_q="self_attn.q_proj",attn_k="self_attn.k_proj",
                   attn_v="self_attn.v_proj",attn_output="self_attn.o_proj",ffn_gate_inp="mlp.gate",
                   ffn_up_shexp="mlp.shared_expert.up_proj",ffn_down_shexp="mlp.shared_expert.down_proj",
                   ffn_gate_shexp="mlp.shared_expert.gate_proj")
    for t in (2,3):
        sidecar=args.checkpoint.with_name(f"qfn-loop-t{t}.gguf")
        reader=gguf.GGUFReader(sidecar)
        tensors={x.name: x.data for x in reader.tensors}
        visited=0
        for k in tensors:
            if not(k.startswith("l.") and k.endswith(".a")): continue
            _,v,name,_=k.split(".")
            v=int(v)
            if v < 16+t*16:
                step=(v-32)%16
                p=(v-32)//16
                rem=t-2-p
                prefix=f"core_steps.{step}.layer."+mapping[name]
            else:
                p=rem=None
                prefix=f"coda.{v-(16+t*16)}."+mapping[name]
            a,b=fold_lora_pair(ck,prefix,lora_alpha=32.0,p_idx=p,rem_idx=rem,per_pass=p is not None,dtype=torch.float32)
            a=a.T; b=b.T
            if name == "attn_qkv": b=torch.cat((b[:4096],b[4096:][indices[128]]))
            if name == "attn_gate": b=b[indices[128]]
            if name in ("ssm_alpha","ssm_beta"): b=b[indices[1]]
            if name == "ssm_out": a=a[:,indices[128]]
            np.testing.assert_array_equal(tensors[k],a.numpy())
            np.testing.assert_array_equal(tensors[k[:-1]+"b"],b.numpy())
            visited+=1
        print(f"T={t}: exactly matched {visited} complete converted GDN/QSA/router/shared-expert LoRA pairs",flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            fixture=Path(tmp)/"oracle.f32"
            with fixture.open("wb") as f:
                anchor.numpy().tofile(f); prev.numpy().tofile(f)
                for p in range(t-1):
                    opts=dict(p_idx=p, rem_idx=t-2-p, per_pass=True)
                    entry=HCPreFoldedWorkspaceEntry(2560,4,128)
                    entry.load_from_ckpt(ck,**opts)
                    entry(anchor,prev).numpy().tofile(f)
                    for i in range(16):
                        mix=HCPreFoldedCrossPassMixer(2560,4,128)
                        mix.load_from_ckpt(ck,step_idx=i,**opts)
                        mix(anchor,prev).numpy().tofile(f)
            subprocess.run([args.probe,sidecar,fixture],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("strata",type=Path)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("probe",type=Path)
    run(parser.parse_args())
