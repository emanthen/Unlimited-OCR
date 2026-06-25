#!/bin/bash
# Preflight check: verify SGLang unlimited_ocr imports before running infer.py.
# Run this once after installing the wheel. Any FAIL line means the wheel is broken
# or transformers is the wrong version.
python -c "
from sglang.srt.models import unlimited_ocr
from sglang.srt.multimodal.processors import unlimited_ocr as proc
print('SGLang unlimited_ocr imports OK')
" || {
  echo '[ERROR] SGLang unlimited_ocr import failed.'
  echo 'Reinstall: pip install wheel/sglang-*.whl --force-reinstall'
  exit 1
}
