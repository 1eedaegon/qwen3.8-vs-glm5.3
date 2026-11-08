"""Pinned Hub metadata, RAM-fitted quant selection, background verified downloads."""
import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from .config import ATTEMPT_RESERVE_GIB, GIB, SELECTION_RESERVE_GIB
from .runner import write_json

DISK_RESERVE = 20 * GIB
DOWNLOAD_ATTEMPTS = 5

# Order = baseline preference. The first quant that fits RAM becomes the baseline
# for all option experiments; other fitting quants are compared at baseline flags.
# NVFP4 checkpoints are not listed: 123.6 GiB (Qwen) / 190.4 GiB (GLM) exceed
# Thor's 122 GiB physical memory, and NVFP4 has a fixed ~4.5 bit width.
CATALOG = {
    "qwen": {"repo": "unsloth/Qwen3.8-Flash-Next-GGUF",
             "quants": [("iq3", "UD-IQ3_XXS"), ("q2", "UD-Q2_K_XL"),
                        ("iq4", "UD-IQ4_XS"), ("q4", "UD-Q4_K_XL")],
             "mtp": ("unsloth/Qwen3.8-Flash-Next-GGUF", "mtp-Qwen3.8-Flash-Next-Q8_0.gguf")},
    "glm": {"repo": "unsloth/GLM-5.3-Flash-GGUF",
            "quants": [("iq1", "UD-IQ1_S"), ("iq1m", "UD-IQ1_M"),
                       ("iq2", "UD-IQ2_XXS"), ("iq3", "UD-IQ3_XXS")],
            "mtp": ("ggml-org/GLM-5.3-Flash-GGUF", "mtp-GLM-5.3-Flash-Q4_0.gguf")},
}


def file_metadata(sibling):
    lfs = sibling.lfs
    sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    return {"path": sibling.rfilename, "size": sibling.size, "sha256": sha}


def candidate(model, quant, info, files):
    if not files or any(type(f["size"]) is not int or f["size"] <= 0 for f in files):
        raise ValueError(f"incomplete file metadata for {info.id}/{model}/{quant}")
    return {"model": model, "quant": quant, "repo": info.id, "revision": info.sha,
            "files": sorted(files, key=lambda f: f["path"]), "bytes": sum(f["size"] for f in files)}


def catalog_metadata(api=None):
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    infos = {}
    def info(repo):
        if repo not in infos:
            infos[repo] = api.model_info(repo, files_metadata=True)
        return infos[repo]
    candidates = []
    for model, entry in CATALOG.items():
        main = info(entry["repo"])
        for quant, folder in entry["quants"]:
            files = [file_metadata(s) for s in main.siblings
                     if s.rfilename.startswith(folder + "/") and s.rfilename.endswith(".gguf")]
            candidates += [candidate(model, quant, main, files)]
        repo, filename = entry["mtp"]
        draft = info(repo)
        candidates += [candidate(model, "mtp", draft,
                                 [file_metadata(s) for s in draft.siblings if s.rfilename == filename])]
    return candidates


def choose_candidates(candidates, memory_bytes, disk_bytes, memory_reserve=SELECTION_RESERVE_GIB * GIB,
                      mtp_reserve=ATTEMPT_RESERVE_GIB * GIB, disk_reserve=DISK_RESERVE, existing=None):
    """Download order: per model baseline then MTP draft, then alternative quants."""
    existing = existing or {}
    fits = lambda c: c["bytes"] + memory_reserve <= memory_bytes
    ordered, skipped = [], []
    alternatives = []
    for model in CATALOG:
        quants = [c for c in candidates if c["model"] == model and c["quant"] != "mtp"]
        primary = next((c for c in quants if fits(c)), None)
        if primary is None:
            skipped += [{**c, "reason": "memory: no quant fits MemAvailable minus reserve"} for c in quants]
            continue
        ordered += [{**primary, "role": "baseline"}]
        for draft in (c for c in candidates if c["model"] == model and c["quant"] == "mtp"):
            if primary["bytes"] + draft["bytes"] + mtp_reserve <= memory_bytes:
                ordered += [{**draft, "role": "mtp"}]
            else:
                skipped += [{**draft, "reason": "memory: baseline + MTP draft + reserve exceed MemAvailable"}]
        for item in quants:
            if item is primary:
                continue
            if fits(item):
                alternatives += [{**item, "role": "alternative"}]
            else:
                skipped += [{**item, "reason": "memory: checkpoint bytes + reserve exceed MemAvailable"}]
    chosen, remaining = [], disk_bytes - disk_reserve
    for item in ordered + alternatives:
        needed = max(0, item["bytes"] - existing.get((item["model"], item["quant"]), 0))
        if needed > remaining:
            skipped += [{**item, "reason": "disk: download would consume reserved free space"}]
        else:
            chosen += [item]
            remaining -= needed
    return chosen, skipped


def safe_path(root, relative):
    root = Path(root).resolve()
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts or not path.resolve().is_relative_to(root):
        raise ValueError(f"unsafe artifact path: {relative}")
    return path


def artifact_root(store, item):
    return safe_path(store, f"models/{item['model']}/{item['quant']}/{item['revision']}")


def artifact_path(store, item):
    """Where the first shard lives once downloaded; known before the download."""
    return str(safe_path(artifact_root(store, item), item["files"][0]["path"]))


def partial_bytes(root, relative):
    """Bytes already in hf_hub_download's resumable .incomplete files for this file."""
    folder = safe_path(root, Path(".cache/huggingface/download") / relative).parent
    name = Path(relative).name
    return sum(p.stat().st_size for p in folder.glob(f"{name}*.incomplete")) if folder.is_dir() else 0


def existing_bytes(store, candidates):
    return {(c["model"], c["quant"]): sum(
        min(p.stat().st_size, f["size"]) if p.is_file() else 0
        for f in c["files"] for p in [safe_path(artifact_root(store, c), f["path"])])
        for c in candidates}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_file(path, metadata):
    if not path.is_file() or path.stat().st_size != metadata["size"]:
        raise ValueError(f"download size mismatch: {path}")
    if metadata.get("sha256") and digest(path) != metadata["sha256"]:
        raise ValueError(f"download SHA256 mismatch: {path}")


def backoff(attempt):
    time.sleep(min(600, 30 * 2**attempt))


def fetch_verified(fetch, item, root, metadata, attempts, wait):
    path = safe_path(root, metadata["path"])
    last = None
    for number in range(attempts):
        try:
            fetch(repo_id=item["repo"], filename=metadata["path"], revision=item["revision"],
                  local_dir=root)
            verify_file(path, metadata)
            return path
        except ValueError as exc:
            path.unlink(missing_ok=True)  # Corrupt file we own; refetch from scratch.
            last = exc
        except Exception as exc:  # Network/Hub errors; hf_hub_download resumes partials.
            last = exc
        print(f"Download retry {number + 1}/{attempts} {metadata['path']}: {last}", flush=True)
        if number + 1 < attempts:
            wait(number)
    raise RuntimeError(f"download failed after {attempts} attempts: {metadata['path']}: {last}")


def download_candidate(item, store, fetch=None, disk_reserve=DISK_RESERVE,
                       attempts=DOWNLOAD_ATTEMPTS, wait=backoff):
    if fetch is None:
        from huggingface_hub import hf_hub_download
        fetch = hf_hub_download
    root = artifact_root(store, item)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "verified.json"
    previous = json.loads(marker.read_text()) if marker.exists() else {}
    for metadata in item["files"]:
        path = safe_path(root, metadata["path"])
        stat = {"size": path.stat().st_size, "mtime": path.stat().st_mtime_ns} if path.is_file() else {}
        if stat and previous.get(metadata["path"]) == {**stat, "sha256": metadata.get("sha256")}:
            continue
        have = path.stat().st_size if path.exists() else partial_bytes(root, metadata["path"])
        missing = max(0, metadata["size"] - have)
        if shutil.disk_usage(root).free < missing + disk_reserve:
            raise RuntimeError(f"disk reserve would be exceeded by {metadata['path']}")
        print(f"Downloading/verifying {item['repo']}/{metadata['path']}", flush=True)
        fetch_verified(fetch, item, root, metadata, attempts, wait)
        previous = {**previous, metadata["path"]: {"size": path.stat().st_size,
                    "mtime": path.stat().st_mtime_ns, "sha256": metadata.get("sha256")}}
        write_json(marker, previous)
    return artifact_path(store, item)


class Activity:
    """Thread-safe (busy, generation) so runs can flag overlap with downloads."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = (False, 0)

    def set_busy(self, busy):
        with self._lock:
            self._state = (busy, self._state[1] + 1)

    def __call__(self):
        with self._lock:
            return self._state


class Downloader:
    """Downloads items sequentially on a daemon thread, in the given order.

    A daemon thread lets Ctrl-C/SIGTERM exit immediately; Hub partial files resume.
    """

    def __init__(self, store, items, status_file, download=download_candidate):
        self.store, self.items, self.status_file = store, list(items), Path(status_file)
        self.download = download
        self.futures = {(i["model"], i["quant"]): Future() for i in self.items}
        self.status = {f"{m}/{q}": "queued" for m, q in self.futures}
        self.activity = Activity()
        self.thread = threading.Thread(target=self._work, name="thorbench-download", daemon=True)

    def start(self):
        write_json(self.status_file, self.status)
        self.thread.start()
        return self

    def _mark(self, item, state):
        self.status = {**self.status, f"{item['model']}/{item['quant']}": state}
        try:
            write_json(self.status_file, self.status)
        except OSError as exc:  # Status is informational; never kill the worker.
            print(f"downloads.json not written: {exc}", flush=True)

    def _work(self):
        try:
            for item in self.items:
                self._one(item)
        finally:
            # Whatever happened, no caller may block forever on path().
            for future in self.futures.values():
                if not future.done():
                    future.set_exception(RuntimeError("download worker stopped"))

    def _one(self, item):
        future = self.futures[(item["model"], item["quant"])]
        if not future.set_running_or_notify_cancel():
            return
        self.activity.set_busy(True)
        self._mark(item, "downloading")
        try:
            path = self.download(item, self.store)
        except Exception as exc:
            future.set_exception(exc)
            self._mark(item, f"failed: {type(exc).__name__}: {exc}")
        else:
            future.set_result(path)
            self._mark(item, "verified")
        finally:
            self.activity.set_busy(False)

    def queued(self, model, quant):
        return (model, quant) in self.futures

    def path(self, model, quant):
        """Block until that artifact is verified; re-raises its download error."""
        return self.futures[(model, quant)].result()


def tiny_metadata():
    from huggingface_hub import HfApi
    repo, filename = "ggml-org/models", "tinyllamas/stories15M-q4_0.gguf"
    info = HfApi().model_info(repo, files_metadata=True)
    entry = next(s for s in info.siblings if s.rfilename == filename)
    return {"model": "smoke", "quant": "q4", "repo": repo, "revision": info.sha,
            "files": [file_metadata(entry)], "bytes": entry.size}
