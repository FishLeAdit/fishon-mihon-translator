"""Turn a trained adapter into one GGUF file that llama-server and the phone can load.

  .venv\\Scripts\\python -m export.merge pilot-250      (makes models/CAT-pilot-250.Q4_K_M.gguf)

Four steps: merge, convert, fix the tokenizer label, shrink. The big in-between files are deleted.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

LLAMA = Path(__file__).resolve().parents[3] / "app/src/main/cpp/llama.cpp"  # the app's own copy
sys.path.insert(0, str(LLAMA / "gguf-py"))
from export.fix_tokenizer import fix  # noqa: E402 (needs the line above)

BASE = "cyberagent/CAT-Translate-0.8b"


def find_quantize():
    """llama-quantize comes with llama-server."""
    found = shutil.which("llama-quantize")
    if not found:
        packages = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WinGet/Packages"
        found = next(packages.glob("ggml.llamacpp*/llama-quantize.exe"), None)
    if not found:
        raise SystemExit("llama-quantize not found. It should be next to llama-server")
    return found


def run(*command):
    """Run another program. Its long log is only shown if it fails."""
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(result.stdout.decode(errors="replace")[-3000:])


def merge(adapter, folder):
    """Add the adapter's changes to CAT's own weights, and save the result as a normal model."""
    # 32-bit numbers while adding, or small changes get rounded away
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, use_kernels=False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.half().save_pretrained(folder)
    # CAT's original tokenizer files: the copy next to the adapter has no tokenizer.model
    original = Path(snapshot_download(BASE, allow_patterns=["*token*"]))
    for file in original.glob("*token*"):
        shutil.copy(file, folder)


def build(adapter, output, kind):
    quantize = find_quantize()
    output.parent.mkdir(exist_ok=True)
    # Same drive as the output, and always cleaned up, also after an error
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        temp = Path(temp)
        print("1/4 Merging")
        merge(adapter, temp / "merged")
        print("2/4 Converting to GGUF")
        run(sys.executable, LLAMA / "convert_hf_to_gguf.py", temp / "merged",
            "--outtype", "f16", "--outfile", temp / "raw.gguf")
        print("3/4 Fixing the tokenizer label")
        fix(temp / "raw.gguf", temp / "fixed.gguf")
        print(f"4/4 Shrinking to {kind}")
        run(quantize, temp / "fixed.gguf", temp / "small.gguf", kind)
        (temp / "small.gguf").rename(output)  # last, so a half-finished file never gets this name
    print(f"\nDone: {output} ({output.stat().st_size / 1e6:.0f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="the --name used for training")
    parser.add_argument("--kind", default="Q4_K_M", help="how to shrink it, e.g. Q4_0")
    args = parser.parse_args()

    adapter = Path("models") / args.name
    output = Path("models") / f"CAT-{args.name}.{args.kind}.gguf"
    if not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"No trained adapter in {adapter}")
    if output.exists():
        raise SystemExit(f"{output} already exists")
    build(adapter, output, args.kind)


if __name__ == "__main__":
    main()
