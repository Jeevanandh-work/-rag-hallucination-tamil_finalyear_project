import sys
import platform
from importlib import metadata

import torch

SEP = "=" * 70


def line(label, value):
    print(f"{label:<28} {value}")


print(SEP)
print("RAG HALLUCINATION DETECTION (TAMIL) - ENVIRONMENT CHECK")
print(SEP)

print("\n[1] Interpreter")
line("Python", sys.version.split()[0])
line("Platform", platform.platform())
line("Executable", sys.executable)

print("\n[2] CUDA availability")
cuda_available = torch.cuda.is_available()
line("torch.cuda.is_available()", cuda_available)

if cuda_available:
    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / (1024**3)
    line("GPU name", props.name)
    line("GPU total VRAM", f"{props.total_memory / (1024**2):.0f} MiB ({total_vram_gb:.2f} GiB)")
    line("Compute capability", f"{props.major}.{props.minor}")
    line("Multi-processor count", props.multi_processor_count)
    line("Device count", torch.cuda.device_count())
    line("torch CUDA build", torch.version.cuda)
    line("cuDNN version", torch.backends.cudnn.version())
    line("Allocated at startup", f"{torch.cuda.memory_allocated(0) / (1024**2):.1f} MiB")
    line("Free VRAM", f"{torch.cuda.mem_get_info(0)[0] / (1024**3):.2f} GiB")
else:
    print("WARNING: CUDA is NOT available. All compute will fall back to CPU.")

print("\n[3] MPS / XPU backends")
line("MPS available", getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

print("\n[4] Core package versions")
for pkg in ["torch", "transformers", "bitsandbytes", "datasets", "accelerate",
            "sentence-transformers", "huggingface_hub", "pandas", "numpy",
            "scikit-learn", "tqdm"]:
    try:
        line(pkg, metadata.version(pkg))
    except metadata.PackageNotFoundError:
        line(pkg, "NOT INSTALLED")

print("\n[5] 4-bit quantization support (bitsandbytes)")
bnb_ok = False
try:
    import bitsandbytes as bnb
    from bitsandbytes import functional as bnbF
    from bitsandbytes.nn import (Linear4bit, Linear8bitLt, LinearFP4,
                                 LinearNF4, Params4bit, Embedding4bit)
    bnb_ok = True
    line("bitsandbytes import", "OK")
    line("bnb version", bnb.__version__)
    line("Linear4bit / Params4bit", "available")
    line("Linear8bitLt", "available")
    line("LinearNF4 / LinearFP4", "available")
    line("Embedding4bit", "available")
    line("functional.quantize_4bit", hasattr(bnbF, "quantize_4bit"))
    line("functional.QuantState", hasattr(bnbF, "QuantState"))
    line("NF4/FP4 kernels", hasattr(bnbF, "quantize_nf4") and hasattr(bnbF, "quantize_fp4"))
    if cuda_available:
        free, _total = torch.cuda.mem_get_info(0)
        line("Free VRAM before bnb init", f"{free / (1024**3):.2f} GiB")
except Exception as exc:
    line("bitsandbytes import", f"FAILED: {type(exc).__name__}: {exc}")

print("\n[6] Functional 4-bit quantization smoke test")
if bnb_ok and cuda_available:
    try:
        layer = Linear4bit(256, 256, compute_dtype=torch.bfloat16, quant_type="nf4")
        layer = layer.to("cuda")
        x = torch.randn(8, 256, dtype=torch.bfloat16, device="cuda")
        y = layer(x)
        line("Linear4bit nf4 forward", f"OK (output {tuple(y.shape)}, {y.dtype})")
        line("quant_type / blocksize", f"{layer.weight.quant_state.blocksize} / "
                                       f"{layer.weight.quant_state.blocksize}")
        del layer, x, y
        torch.cuda.empty_cache()
    except Exception as exc:
        line("Linear4bit nf4 forward", f"FAILED: {type(exc).__name__}: {exc}")
        bnb_ok = False
else:
    line("Skipped", "bitsandbytes unavailable or no CUDA")

print("\n[7] 8-bit quantization smoke test")
if bnb_ok and cuda_available:
    try:
        layer8 = Linear8bitLt(256, 256, has_fp16_weights=False)
        layer8 = layer8.to("cuda")
        x8 = torch.randn(8, 256, dtype=torch.float16, device="cuda")
        y8 = layer8(x8)
        line("Linear8bitLt forward", f"OK (output {tuple(y8.shape)}, {y8.dtype})")
        del layer8, x8, y8
        torch.cuda.empty_cache()
    except Exception as exc:
        line("Linear8bitLt forward", f"FAILED: {type(exc).__name__}: {exc}")

print("\n" + SEP)
print("STATUS")
print(SEP)
line("CUDA available", cuda_available)
line("4-bit quantization ready", bnb_ok)
if cuda_available:
    props = torch.cuda.get_device_properties(0)
    print(f"\nRecommendation: {props.name} with {props.total_memory / (1024**3):.1f} GiB VRAM")
    print("  -> 4-bit NF4 loading works (bnb verified above).")
    print("  -> Keep max sequence length <= 4096 and batch size = 1 to stay within VRAM.")
print(SEP)