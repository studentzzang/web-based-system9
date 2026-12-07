"""Persist reduced spectrogram responses, keyed by source and analysis settings."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from dsp import stft_cache


def cached_display(path, mode, settings, parameters, compute):
    stat = path.stat()
    identity = {
        "path": str(path.resolve()), "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns, "mode": mode, "settings": settings,
    }
    encoded = json.dumps(identity, sort_keys=True)
    identity = json.loads(encoded)
    key = hashlib.sha256(encoded.encode()).hexdigest()
    cache = stft_cache.CACHE_ROOT / "display-v1" / mode / (key + ".json")
    if cache.is_file():
        try:
            stored = json.loads(cache.read_text(encoding="utf8"))
            payload = stored["payload"]
            frequencies, times, db = (payload[k] for k in ("frequencies", "times", "db"))
            if (stored["identity"] == identity and isinstance(stored["parameters"], dict)
                    and isinstance(frequencies, list) and isinstance(times, list)
                    and isinstance(db, list) and payload["shape"] == [len(frequencies), len(times)]
                    and len(db) == len(frequencies)
                    and all(isinstance(row, list) and len(row) == len(times) for row in db)
                    and (mode != "stft" or isinstance(payload["cache_hit"], bool))):
                parameters.update(stored["parameters"])
                return payload, True
        except (OSError, ValueError, KeyError, TypeError):
            pass
    payload = compute()
    # A source changed during computation must not be published under its old key.
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        return payload, False
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=cache.parent,
                                             suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"identity": identity, "parameters": parameters, "payload": payload},
                          stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            os.replace(temporary, cache)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except OSError:
        # A read-only or full cache directory must not prevent analysis.
        pass
    return payload, False
