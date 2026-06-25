# Changes

## Fix 1 — SGLang `unlimited_ocr` silent import failure (Critical — root cause of issue #12)

**File:** `wheel/sglang_extracted/sglang/srt/models/deepseek_ocr.py` (line 30)  
**Also:** `wheel/sglang-0.0.0.dev11416+g92e8bb79e-py3-none-any.whl` (repacked)  
**Also:** `check_env.sh` (new preflight script)

**Root cause:** `deepseek_ocr.py` imported `get_rel_pos` from
`transformers.models.vitdet.modeling_vitdet`. This internal helper function was
removed from the public API in `transformers 5.x`. The wheel's own metadata
requires `transformers==5.3.0`, so the import silently failed at server startup.
SGLang logs "Ignore import error" and then crashes with `ValueError: no architecture
registered` because `UnlimitedOCRForCausalLM` never loaded.

**Fix:** Removed the external import and inlined `get_rel_pos` directly in
`deepseek_ocr.py`. The implementation is verbatim from the transformers 4.x
source — a straightforward relative positional embedding interpolation function
with no external state. Updated the wheel RECORD file with the new SHA256 hash
and repacked the wheel.

**Verification:** Run `bash check_env.sh` after `pip install wheel/sglang-*.whl`.

---

## Fix 2 — Missing `--trust-remote-code` in SGLang server launch

**File:** `infer.py` — `start_server()` function (~line 98)

**Root cause:** The `UnlimitedOCRForCausalLM` class lives in a custom
`modeling_unlimited_ocr.py` on Hugging Face. SGLang's model loader calls
`AutoModel.from_pretrained(..., trust_remote_code=False)` by default, which
refuses to execute remote code and raises a `ValueError` before the model
architecture is registered.

**Fix:** Added `"--trust-remote-code"` to the `cmd` list immediately after
`args.model_dir` so every server launch passes the flag.

---

## Fix 3 — `max_tokens` missing from inference payload

**File:** `infer.py` — constants section + `infer_one()` function + `parse_args()`

**Root cause:** The inference payload had no `max_tokens` field. SGLang's
default is to generate until the full context window is exhausted. For a
32 768-token context window, image tokens + prompt tokens already consume a
portion of that budget before generation starts. Without capping `max_tokens`,
pathological inputs (dense tables, repetitive text) generate until
`REQUEST_TIMEOUT` (20 minutes), holding a GPU slot the entire time.

**Fix:**
- Added constant `IMAGE_TOKEN_HEADROOM = 4096` — a conservative estimate of
  the tokens consumed by the image and prompt before generation begins.
- Added `"max_tokens": CONTEXT_LENGTH - headroom` to the payload dict.
- Added CLI arg `--image_token_headroom` (default `4096`) so power users can
  tune the budget without editing source.

---

## Fix 4 — PDF page ordering comment

**File:** `infer.py` — `build_jobs()` function

**Root cause / risk:** `collect_dataset_images()` sorts images by file size
descending to maximise GPU utilisation (largest images processed first). The
PDF branch of `build_jobs()` correctly does **not** call
`collect_dataset_images()`, so page order is already preserved. However,
nothing in the code made this intentional — a future contributor could
"helpfully" add a size-based sort and silently scramble output page numbers.

**Fix:** Added an explicit `# DO NOT sort` comment above the enumeration loop
to document that the absence of sorting is deliberate.

---

## Fix 5 — PDF temp directory never cleaned up

**File:** `infer.py` — imports section + `pdf_to_images()` function

**Root cause:** `tempfile.mkdtemp()` creates a directory that the OS never
removes automatically. At 300 DPI, a 100-page PDF produces roughly 500 MB of
PNG files in `/tmp`. Running `infer.py` multiple times fills the disk silently.

**Fix:** Added `import atexit` and `import shutil` to the top-level imports.
Registered `shutil.rmtree(tmp_dir, ignore_errors=True)` via `atexit.register()`
immediately after creating the temp directory. The directory is cleaned up when
the Python interpreter exits, regardless of whether the run succeeded or failed.

---

## Fix 6 — Log file handle leaks on `Popen` exception

**File:** `infer.py` — `start_server()` function

**Root cause:** `start_server()` opens a log file and then calls
`subprocess.Popen`. If `Popen` raises (bad executable path, permission denied,
missing `sglang` module), the file handle is leaked and the subprocess it was
meant to capture is left orphaned. On repeated failed starts this accumulates
open file handles.

**Fix:** Wrapped `subprocess.Popen(...)` in a `try/except Exception` block.
On any exception the log file is closed before the exception propagates, leaving
no dangling handles.

---

## Fix 7 — README kernels version pin conflicts with wheel metadata

**File:** `README.md` — SGLang setup section

**Root cause:** The README instructed users to run `uv pip install kernels==0.11.7`.
The bundled wheel's own `METADATA` declares `Requires-Dist: kernels` with no
version constraint. Pinning to `0.11.7` overrides pip/uv's solver and can
install a version that is incompatible with the user's CUDA toolkit or with
`quack-kernels>=0.3.0` (a separate dependency declared by the wheel). It also
gives users a false sense that `0.11.7` has been validated.

**Fix:** Replaced `kernels==0.11.7` with `kernels` (unversioned) and added an
inline comment explaining why the version should not be pinned manually.
