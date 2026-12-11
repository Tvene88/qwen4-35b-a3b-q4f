import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import ml_dtypes  # register bfloat16 with numpy so astype(float32) works
import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf

# Looped-Qwen4-35B-A3B sidecar identities (sliderforthewin/Looped-Qwen4-35B-A3B,
# sushi/default_t{2,3}). Reject unknown digests rather than silently mapping a
# differently-trained adapter.
#
# The per-pass gates in these exports are folded for one total depth (the trainer
# conditions each pass on the number of passes still to run), so a sidecar is only
# valid at the depth it was exported for: a T=2 overlay must come from default_t2,
# not from the pass-1 tensors of default_t3.
SIDECARS = {
    # v2.2 (upstream release of 2026-12-07, revision 1574631bdf25566d969a65292cc41234da4228c8)
    "0ea469a73beed5b4efbe1e629bbd96318e6579055a1c185bcc147655f352cddc": 3,
    "2795b9111492ce5a1a4afab373f322f85dd66e1e47d9450642dbb6aa537ab23b": 2,
    # v1.0 (2026-12-05, superseded by v2.2)
    "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc": 3,
}

# Qwen4-35B-A3B geometry (sidecar manifest + base GGUF qwen4exp.* metadata).
HC = 4
H = 2048
W = HC * H  # 8192
RANK = 128
CORE_START = 12
CORE_END = 28
MIXER_LIDS = [15, 19, 23, 27]


def convert(sidecar, output, passes):
    with sidecar.open("rb") as f:
        sidecar_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sidecar_sha not in SIDECARS:
        raise ValueError("Unexpected Looped-Qwen4-35B-A3B sidecar digest")
    if SIDECARS[sidecar_sha] != passes:
        raise ValueError(
            f"This sidecar was exported for T={SIDECARS[sidecar_sha]}; "
            f"convert the T={passes} export for a T={passes} overlay"
        )

    core_size = CORE_END - CORE_START  # 16

    with safe_open(sidecar, framework="np") as st:
        unused = set(st.keys())

        def rd(key):
            unused.discard(key)
            return np.asarray(st.get_tensor(key)).astype(np.float32)

        def flat_hw(x):
            # [HC, H] -> [W] in the ggml flat order (hidden fastest, then stream):
            # row-major flatten of [HC, H] puts element (s, h) at offset s*H + h,
            # which equals the ggml [H, HC] linear index h + H*s. Matches flat().
            return np.ascontiguousarray(np.asarray(x, dtype=np.float32).reshape(-1))

        def prefold(x):
            # GroupedRMSNorm stores a zero-centered weight; the formula uses (1 + w).
            return 1.0 + flat_hw(x)

        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            target = Path(temp) / "overlay.gguf"
            w = gguf.GGUFWriter(target, "qwen4exp")
            w.add_string("general.type", "loop_adapter")
            w.add_uint32(
                "loop.version", 2
            )  # v4 (Qwen4-35B): per-stream rms_match + delta_rms_match
            w.add_uint32("loop.passes", passes)
            w.add_uint32("loop.hidden_size", H)
            w.add_uint32("loop.hc_count", HC)
            w.add_uint32("loop.core_start", CORE_START)
            w.add_uint32("loop.core_end", CORE_END)
            w.add_string("loop.source_sha256", sidecar_sha)

            def add(key, array):
                w.add_tensor(key, np.ascontiguousarray(array, dtype=np.float32))

            # Shared workspace-entry tensors: one set reused by every extra pass.
            # gguf-py writes ne[0]=numpy.shape[-1] (gguf_writer reverses dims), and
            # the adapter's require() wants ne[0]=2W for e.*.a / ne[0]=W for m.*.a.
            # The sidecar stores the *_t (transposed) low-rank factors, so transpose
            # them back to the reference orientation before writing.
            entry_a = rd("workspace_entry.entry_a_t").T  # [rank, 2W]
            entry_b = rd("workspace_entry.entry_b_t").T  # [W, rank]
            norm_s = prefold(rd("workspace_entry.norm_s.weight"))  # [W]
            norm_a = prefold(rd("workspace_entry.norm_a.weight"))  # [W]

            # Shared per-mixer tensors: one set per mixer layer, reused across passes.
            mixer_a, mixer_b, mixer_n = {}, {}, {}
            for lid in MIXER_LIDS:
                mixer_a[lid] = rd(f"mixer.{lid}.mix_a_t").T  # [rank, W]
                mixer_b[lid] = rd(f"mixer.{lid}.mix_b_t").T  # [W, rank]
                mixer_n[lid] = prefold(rd(f"mixer.{lid}.norm.weight"))  # [W]

            for p in range(1, passes):
                ev = CORE_END + (p - 1) * core_size  # entry virtual layer: 28, 44
                add(f"e.{ev}.ns", norm_s)
                add(f"e.{ev}.na", norm_a)
                add(f"e.{ev}.a", entry_a)
                add(f"e.{ev}.b", entry_b)
                add(f"e.{ev}.gs", flat_hw(rd(f"pass.{p}.workspace_entry.gs_tanh")))
                add(f"e.{ev}.gm", flat_hw(rd(f"pass.{p}.workspace_entry.gm")))
                for lid in MIXER_LIDS:
                    mv = ev + (lid - CORE_START)  # mixer virtual layer
                    add(f"m.{mv}.n", mixer_n[lid])
                    add(f"m.{mv}.a", mixer_a[lid])
                    add(f"m.{mv}.b", mixer_b[lid])
                    add(f"m.{mv}.g", flat_hw(rd(f"pass.{p}.mixer.{lid}.gamma")))
                    add(
                        f"m.{mv}.dk",
                        flat_hw(rd(f"pass.{p}.mixer.{lid}.one_plus_dkappa")),
                    )

            if unused:
                raise ValueError(
                    "Unmapped sidecar tensors: " + ", ".join(sorted(unused))
                )

            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            os.replace(target, output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Convert the Looped-Qwen4-35B-A3B sidecar to an auxiliary Qwen4-35B GGUF loop overlay."
    )
    ap.add_argument("sidecar", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--passes", type=int, choices=[2, 3], default=3)
    args = ap.parse_args()
    convert(args.sidecar, args.output, args.passes)
