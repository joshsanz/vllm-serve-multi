"""GB10 (sm_121) enablement for the NemoChonk fork, applied to the installed
vllm package. The fork gates its kernels on sm_90 / sm_100 family; each edit
below is an exact-match replacement and fails the image build if the source
text has moved. Add an entry only when a run shows it is needed.

usage: python3 sm12x.py <site-packages/vllm>
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
M = "models/mistral/mistral_large5/nvidia/"

EDITS = [
    # Packed MXFP4 routed experts: the CuTe-DSL W4A8 kernel is sm_100/103 only,
    # so take the Hopper branch (generic Mxfp4MoEMethod, backend chosen by vLLM).
    (M + "mxfp4_routed_experts.py",
     "            if current_platform.is_device_capability(90):\n"
     "                if self.packed_routed_experts:",
     "            if current_platform.is_device_capability(\n"
     "                90\n"
     "            ) or current_platform.is_device_capability_family(120):\n"
     "                if self.packed_routed_experts:"),
    # Sparse-MQA backend (Triton kernels) rejects non-9/10 majors.
    (M + "sparse_mqa.py",
     "return capability.major in (9, 10)",
     "return capability.major in (9, 10, 12)"),
]

for rel, old, new in EDITS:
    p = root / rel
    s = p.read_text()
    assert s.count(old) == 1, f"{rel}: expected exactly one match, got {s.count(old)}"
    p.write_text(s.replace(old, new))
    print("patched", rel)
