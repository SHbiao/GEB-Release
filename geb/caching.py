"""Six-key content-addressed SHA-256 JSONL cache for reproducible frozen-VLM inference."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

MODULE_VERSION = "geb_v1_frozen"


def sha16(text: str) -> str:
    """Return first 16 hex chars of SHA-256 over UTF-8 text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def sha256_str(text: str) -> str:
    """Return full 64-char SHA-256 hex digest over UTF-8 text."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj: Any) -> str:
    """Compute canonical SHA-256 digest over a JSON-serializable object."""
    return sha256_str(json.dumps(obj, ensure_ascii=False, sort_keys=True))


def make_cache_key(
    image_sha256: str,
    model_revision: str,
    prompt_hash: str,
    input_hash: str,
    generation_config: dict,
    module_version: str = MODULE_VERSION,
) -> str:
    """Build six-key content-addressed cache key preventing cross-version leakage."""
    return sha256_obj({
        "image_sha256": image_sha256,
        "model_revision": model_revision,
        "prompt_hash": prompt_hash,
        "module_version": module_version,
        "input_hash": input_hash,
        "generation_config": generation_config,
    })


class SafeJsonlCache:
    """Append-only JSONL cache keyed strictly by six-field content-addressed `cache_key`."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path is not None else None
        self.data: Dict[str, dict] = {}
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            rec = json.loads(line)
                            if "cache_key" in rec:
                                self.data[str(rec["cache_key"])] = rec
                        except Exception:
                            pass

    def get(self, key: str) -> Optional[dict]:
        return self.data.get(key)

    def __contains__(self, key: str) -> bool:
        return key in self.data

    def __len__(self) -> int:
        return len(self.data)

    def put(self, key: str, record: dict, fh=None) -> None:
        rec = dict(record)
        rec["cache_key"] = key
        self.data[key] = rec
        if self.path is None:
            return
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        if fh is not None:
            fh.write(line)
            fh.flush()
        else:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
