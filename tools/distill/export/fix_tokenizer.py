"""Correct the tokenizer label in a CAT GGUF, so llama.cpp splits text the way CAT was trained.

  pip install gguf
  python -m export.fix_tokenizer IN.gguf OUT.gguf

CAT's tokenizer is a Unigram one, but the converter labels it "llama", a different kind. Then
"Japanese" reaches the model as "J ap an ese". llama.cpp's name for Unigram is "t5".
Only the label changes, not the model itself. Needed again after every conversion.
"""
import sys
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata


def fix(source, target):
    if target.exists():
        raise SystemExit(f"{target} already exists")
    reader = gguf.GGUFReader(source)
    label = reader.get_field("tokenizer.ggml.model").contents()
    if label != "llama":
        raise SystemExit(f"Expected the label 'llama', found {label!r}. Nothing to do")
    writer = gguf.GGUFWriter(target, reader.get_field("general.architecture").contents())
    kinds = gguf.GGUFValueType
    copy_with_new_metadata(reader, writer, {
        "tokenizer.ggml.model": MetadataDetails(kinds.STRING, "t5"),
        "tokenizer.ggml.remove_extra_whitespaces": MetadataDetails(kinds.BOOL, False),
    }, [])


if __name__ == "__main__":
    fix(*map(Path, sys.argv[1:]))
