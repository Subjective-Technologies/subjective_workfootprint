"""Local model adapters and the shared inference lock (private module).

Nothing here touches the network except `install_embedding_model`, which the
CLI only runs on an explicit user request.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import time
from pathlib import Path

MANIFEST = json.loads((Path(__file__).with_name("models.json")).read_text(encoding="utf-8"))


def worktwins_home() -> Path:
    return Path(os.environ.get("WORKTWINS_HOME") or Path.home() / ".worktwins")


def default_output_dir() -> Path:
    return Path(os.environ.get("WORK_FOOT_PRINT_PATH") or worktwins_home() / "work_foot_print")


def hub_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _repo_dir(model_id: str) -> Path:
    return hub_cache_dir() / ("models--" + model_id.replace("/", "--"))


def cached_revision(model_id: str) -> str | None:
    ref = _repo_dir(model_id) / "refs" / "main"
    try:
        sha = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return sha if (_repo_dir(model_id) / "snapshots" / sha).is_dir() else None


def snapshot_complete(model_id: str, revision: str | None, files=None) -> bool:
    if not revision:
        return False
    snap = _repo_dir(model_id) / "snapshots" / revision
    if not snap.is_dir():
        return False
    if files:
        return all((snap / name).exists() for name in files)
    return any(snap.glob("*.safetensors")) or any(snap.glob("*.bin"))


def model_status() -> dict:
    q = MANIFEST["qwen"]
    e = MANIFEST["embedding"]
    q_rev = q.get("revision") or cached_revision(q["model_id"])
    return {
        "hub_cache": str(hub_cache_dir()),
        "qwen": {"model_id": q["model_id"], "revision": q_rev, "installed": snapshot_complete(q["model_id"], q_rev),
                 "approx_size_mb": q["approx_size_mb"], "license": q["license"]},
        "embedding": {"model_id": e["model_id"], "revision": e["revision"], "dimensions": e["dimensions"],
                      "installed": snapshot_complete(e["model_id"], e["revision"], e["files"]),
                      "approx_size_mb": e["approx_size_mb"], "license": e["license"]},
    }


def install_embedding_model() -> dict:
    """Download the pinned embedding model into the Hugging Face cache. Explicit, user-initiated only."""
    from huggingface_hub import snapshot_download

    e = MANIFEST["embedding"]
    snapshot_download(repo_id=e["model_id"], revision=e["revision"], allow_patterns=list(e["files"]),
                      cache_dir=str(hub_cache_dir()))
    ref = _repo_dir(e["model_id"]) / "refs" / "main"
    if not ref.exists():
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(e["revision"], encoding="utf-8")
    return model_status()["embedding"]


def lock_path() -> Path:
    return worktwins_home() / "locks" / "local-inference.lock"


@contextlib.contextmanager
def inference_lock(path: Path | None = None, cancelled=None, poll: float = 0.25):
    """Cross-process exclusive lock so local Qwen calls from the pipeline and the generator never overlap."""
    target = Path(path or lock_path())
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(str(target), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while True:
            if _try_lock(fd):
                break
            if cancelled is not None and cancelled():
                raise InterruptedError("cancelled while waiting for the inference lock")
            time.sleep(poll)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _try_lock(fd: int) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _cpu_threads() -> int:
    raw = os.environ.get("WORKFOOTPRINT_THREADS")
    if raw and raw.isdigit():
        return max(1, int(raw))
    return max(1, (os.cpu_count() or 2) // 2)


QWEN_MIN_FREE_GPU_BYTES = 4 * 1024 ** 3


def accelerator_status() -> dict:
    """What the story model would run on, without loading it. Never raises."""
    requested = (os.environ.get("WORKFOOTPRINT_DEVICE") or "auto").strip().lower()
    info = {"requested": requested, "device": "cpu", "name": None, "reason": None}
    if requested == "cpu":
        info["reason"] = "forced by WORKFOOTPRINT_DEVICE"
        return info
    try:
        import warnings

        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cuda = torch.cuda.is_available()
        if cuda:
            free, _total = torch.cuda.mem_get_info()
            info["name"] = torch.cuda.get_device_name(0)
            if free >= QWEN_MIN_FREE_GPU_BYTES:
                info["device"] = "cuda"
            else:
                info["reason"] = f"GPU has {free // 1024 ** 2} MiB free, needs {QWEN_MIN_FREE_GPU_BYTES // 1024 ** 2}"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["device"], info["name"] = "mps", "Apple GPU"
        elif torch.version.cuda:
            info["reason"] = f"torch built for CUDA {torch.version.cuda} cannot use this GPU driver"
        else:
            info["reason"] = "no GPU available to torch"
    except Exception as exc:  # noqa: BLE001 - status must never fail the caller
        info["reason"] = f"GPU check failed: {type(exc).__name__}"
    if requested in ("cuda", "mps") and info["device"] != requested:
        info["reason"] = (info["reason"] or "") + f"; {requested} requested, using cpu"
    return info


class QwenTextModel:
    """Local Qwen2.5 text model loaded from the same Hugging Face cache the pipeline uses.

    Runs on the GPU in half precision when one is usable, otherwise on CPU in float32.
    """

    def __init__(self, model_id: str | None = None, *, device: str | None = None, timeout_s: float = 240.0):
        self.model_id = model_id or MANIFEST["qwen"]["model_id"]
        self.revision = MANIFEST["qwen"].get("revision") or cached_revision(self.model_id)
        self.device = device
        self.timeout_s = timeout_s
        self.fallback_reason = None
        self._model = None
        self._tokenizer = None

    def ensure_loaded(self):
        if self._model is not None:
            return
        if not snapshot_complete(self.model_id, self.revision):
            raise FileNotFoundError(f"{self.model_id} is not in the local model cache ({hub_cache_dir()})")
        from transformers import AutoTokenizer

        kwargs = {"revision": self.revision, "local_files_only": True}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        if self.device is None:
            status = accelerator_status()
            self.device, self.fallback_reason = status["device"], status["reason"]
        if self.device != "cpu":
            try:
                self._load(self.device)
                return
            except (RuntimeError, MemoryError) as exc:
                self.fallback_reason = f"{self.device} load failed: {type(exc).__name__}"
                self._release()
                self.device = "cpu"
        self._load("cpu")

    def _load(self, device: str):
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_num_threads(_cpu_threads())
        # float16, not bfloat16: on the gold set it reproduces the CPU float32 output; bfloat16 did not.
        dtype = torch.float32 if device == "cpu" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(self.model_id, revision=self.revision, local_files_only=True,
                                                     torch_dtype=dtype)
        self._model = model.to(device).eval()

    def _release(self):
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def complete(self, system: str, user: str, max_new_tokens: int) -> str:
        import torch

        self.ensure_loaded()
        if self.device == "cpu":
            return self._complete(system, user, max_new_tokens)
        try:
            return self._complete(system, user, max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            self.fallback_reason = "GPU ran out of memory during generation"
            self._release()
            self.device = "cpu"
            self._load("cpu")
            return self._complete(system, user, max_new_tokens)

    def _complete(self, system: str, user: str, max_new_tokens: int) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        deadline = time.monotonic() + self.timeout_s
        timed_out = {"value": False}

        class _Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                if time.monotonic() > deadline:
                    timed_out["value"] = True
                    return True
                return False

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._tokenizer([prompt], return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                stopping_criteria=StoppingCriteriaList([_Deadline()]),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        if timed_out["value"]:
            raise TimeoutError(f"Qwen generation exceeded {self.timeout_s:.0f}s")
        generated = output[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class MiniLMEmbedder:
    """Pinned sentence-transformers/all-MiniLM-L6-v2 via transformers: mean pooling + L2 normalization on CPU."""

    def __init__(self, *, device: str = "cpu", batch_size: int = 32):
        spec = MANIFEST["embedding"]
        self.model_id = spec["model_id"]
        self.revision = spec["revision"]
        self.dimensions = spec["dimensions"]
        self.max_tokens = spec["max_tokens"]
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._tokenizer = None

    def ensure_loaded(self):
        if self._model is not None:
            return
        if not snapshot_complete(self.model_id, self.revision, MANIFEST["embedding"]["files"]):
            raise FileNotFoundError(f"{self.model_id}@{self.revision[:8]} is not installed ({hub_cache_dir()})")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(_cpu_threads())
        kwargs = {"revision": self.revision, "local_files_only": True}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, **kwargs)
        self._model = AutoModel.from_pretrained(self.model_id, **kwargs).to(self.device).eval()

    def embed(self, texts: list[str]) -> list[list[float]]:
        import torch

        self.ensure_loaded()
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start: start + self.batch_size]
            enc = self._tokenizer(chunk, padding=True, truncation=True, max_length=self.max_tokens,
                                  return_tensors="pt").to(self.device)
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.extend([[float(v) for v in row] for row in pooled.cpu().tolist()])
        return out


def l2(vec) -> float:
    return math.sqrt(sum(v * v for v in vec))
