"""
Check the lab environment after `uv sync`:

    python check_env.py

Prints the versions and the GPU, and checks access to the gated Hugging Face models used in the lab.
"""

import sys

import torch
import transformers

import kvpress

EXPECTED = {"torch": "2.6.0+cu124", "transformers": "5.2.0"}
GATED_MODELS = ["meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct", "google/gemma-2b"]


def main():
    ok = True
    print(f"python        {sys.version.split()[0]}")
    for name, version in [("torch", torch.__version__), ("transformers", transformers.__version__)]:
        match = version == EXPECTED[name]
        ok &= match
        print(f"{name:13s} {version:14s} {'OK' if match else 'expected ' + EXPECTED[name]}")
    print(f"kvpress       {kvpress.__file__}")

    if not torch.cuda.is_available():
        print("CUDA          NOT available: check the GPU and the NVIDIA driver (nvidia-smi)")
        sys.exit(1)
    props = torch.cuda.get_device_properties(0)
    print(f"GPU           {props.name}, {props.total_memory / 2**30:.1f} GiB, compute capability {props.major}.{props.minor}")
    if props.total_memory < 14 * 2**30:  # a 16 GB T4 reports about 14.7 GiB
        ok = False
        print("              the lab needs a GPU with at least 16 GB of memory")
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    torch.testing.assert_close((x @ x.T).float().cpu(), x.float().cpu() @ x.float().cpu().T, atol=0.5, rtol=1e-2)
    print("CUDA          OK (float16 matmul on the GPU)")

    try:
        from huggingface_hub import auth_check

        for model in GATED_MODELS:
            auth_check(model)
            print(f"access        {model}: OK")
    except Exception as e:
        ok = False
        print(f"access        FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
        print("              request access on the model page, then run `hf auth login`")

    print("\nAll checks passed." if ok else "\nSome checks failed, see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
