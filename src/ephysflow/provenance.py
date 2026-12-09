"""Content-bound SHA-256 provenance manifests for EphysFlow stages and custom analyses."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Iterator, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from . import __version__

_DIR_HASH_MAX_FILES = 100000
_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[str, threading.Lock] = {}


def full_sha256(path: str | Path, block_size: int = 16 * 1024 * 1024) -> str:
    """Compute full-content SHA-256 across 100% of file bytes (C-accelerated via hashlib.file_digest)."""
    with Path(path).open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        while chunk := handle.read(block_size):
            digest.update(chunk)
        return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def input_fingerprint(path: str | Path) -> dict[str, Any]:
    """Content-complete fingerprint covering 100% of bytes (no head/tail truncation for large >64 MiB files)."""
    p = Path(path)
    if not p.exists():
        return {"kind": "missing"}
    if p.is_file():
        size = int(p.stat().st_size)
        return {"kind": "file", "size": size, "sha256": full_sha256(p)}
    digest = hashlib.sha256()
    n_files = 0
    total = 0
    for child in sorted(item for item in p.rglob("*") if item.is_file()):
        size = int(child.stat().st_size)
        n_files += 1
        total += size
        digest.update(str(child.relative_to(p)).encode("utf-8"))
        digest.update(str(size).encode("utf-8"))
        if n_files <= _DIR_HASH_MAX_FILES:
            digest.update(full_sha256(child).encode("utf-8"))
    return {
        "kind": "directory",
        "n_files": n_files,
        "size": total,
        "tree_sha256": digest.hexdigest(),
    }


def package_versions(names: Sequence[str]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def pipeline_git_commit() -> str | None:
    package_dir = Path(__file__).resolve().parent
    try:
        top = subprocess.check_output(
            ["git", "-C", str(package_dir), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", top, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit or None
    except (OSError, subprocess.CalledProcessError):
        return None


def read_run_manifest(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def stale_manifest_inputs(manifest_path: str | Path) -> list[dict[str, str]]:
    p = Path(manifest_path)
    manifest = read_run_manifest(p)
    if manifest is None:
        return [{"status": "unverifiable", "path": str(p), "reason": "missing or unreadable run_manifest.json"}]
    recorded = manifest.get("input_fingerprints")
    if not isinstance(recorded, dict):
        return [{"status": "unverifiable", "path": str(p), "reason": "manifest lacks input_fingerprints"}]
    problems: list[dict[str, str]] = []
    for input_path, expected in recorded.items():
        if not isinstance(expected, dict):
            continue
        current = input_fingerprint(input_path)
        if current.get("kind") == "missing":
            problems.append({"status": "missing", "path": str(input_path), "reason": "input no longer exists"})
        elif current != expected:
            problems.append(
                {"status": "changed", "path": str(input_path), "reason": "content differs from recorded fingerprint"}
            )
    return problems


def write_run_manifest(
    output_path: str | Path,
    command: str,
    inputs: Sequence[str | Path],
    config: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
    pinned_input_fingerprints: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    resolved_inputs = [str(Path(item).expanduser().resolve()) for item in inputs]
    pinned_resolved = {
        str(Path(k).expanduser().resolve()): dict(v)
        for k, v in (pinned_input_fingerprints or {}).items()
    }
    input_fps = {
        item: (pinned_resolved[item] if item in pinned_resolved else input_fingerprint(item))
        for item in dict.fromkeys(resolved_inputs)
    }
    payload: dict[str, Any] = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": str(command),
        "pipeline_version": __version__,
        "git_commit": pipeline_git_commit(),
        "inputs": list(dict.fromkeys(resolved_inputs)),
        "input_fingerprints": input_fps,
        "config": config,
        "config_sha256": canonical_json_sha256(config),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(
            ["ephysflow", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "spikeinterface", "neo"]
        ),
        "extra": extra or {},
    }
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


@contextmanager
def _dir_commit_lock(final_resolved: Path) -> Iterator[None]:
    """Serialize commits to the same resolved output directory across threads and OS processes (TMPDIR-independent)."""
    key = str(final_resolved)
    with _DIR_LOCKS_GUARD:
        t_lock = _DIR_LOCKS.get(key)
        if t_lock is None:
            t_lock = threading.Lock()
            _DIR_LOCKS[key] = t_lock
    final_resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_file = final_resolved.parent / f".{final_resolved.name}.commit.lock"
    with t_lock:
        fd: int | None = None
        try:
            if fcntl is not None:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            if fd is not None and fcntl is not None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


@contextmanager
def staged_output_transaction(
    final_out: str | Path,
    *,
    manifest_name: str = "run_manifest.json",
    legacy_owned_files: Sequence[str] = (),
) -> Iterator[Path]:
    """Compute in a temp staging dir; serialize read-old -> purge-stale -> replace -> publish under one lock."""
    final_resolved = Path(final_out).expanduser().resolve()
    final_resolved.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".stage_{final_resolved.name}_", dir=str(final_resolved.parent)))
    try:
        yield stage_dir
        new_manifest = read_run_manifest(stage_dir / manifest_name)
        if new_manifest is None:
            raise RuntimeError(f"Output staging failed to produce {manifest_name}")
        new_owned = {str(x) for x in ((new_manifest.get("extra") or {}).get("produced_files") or [])}

        with _dir_commit_lock(final_resolved):
            # Re-verify load-time pinned input fingerprints BEFORE publishing so concurrent bundle re-locks
            # or mid-run precheck updates can NEVER publish stale outputs stamped with a newer bundle hash!
            stale_at_commit = stale_manifest_inputs(stage_dir / manifest_name)
            if stale_at_commit:
                raise RuntimeError(
                    "Input bundle or upstream artifact changed while analysis was running "
                    f"(stale={stale_at_commit}); refusing to publish stale results."
                )
            for in_path in (new_manifest.get("input_fingerprints") or {}):
                p_in = Path(str(in_path))
                if p_in.name == "bundle_lock.json" and p_in.is_file():
                    from .core.bundle import verify_bundle_lock_status

                    b_ok, b_state, b_reason, _ = verify_bundle_lock_status(p_in.parent)
                    if not b_ok:
                        raise RuntimeError(
                            f"Canonical bundle became {b_state!r} while analysis was running ({b_reason}); "
                            "refusing to publish stale results."
                        )

            if not final_resolved.exists():
                os.replace(stage_dir, final_resolved)
                return

            old_owned: set[str] = set()
            old_manifest = read_run_manifest(final_resolved / manifest_name)
            if old_manifest is not None:
                old_extra = old_manifest.get("extra") or {}
                if isinstance(old_extra.get("produced_files"), (list, tuple, set)):
                    old_owned.update(str(x) for x in old_extra["produced_files"])
                else:
                    old_owned.update(str(x) for x in legacy_owned_files)
                if isinstance(old_extra.get("figures"), (list, tuple, set)):
                    for fp in old_extra["figures"]:
                        try:
                            old_owned.add(str(Path(fp).resolve().relative_to(final_resolved)))
                        except ValueError:
                            pass
            elif legacy_owned_files and (final_resolved / "recipe_summary.json").is_file():
                old_owned.update(str(x) for x in legacy_owned_files)

            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".backup_{final_resolved.name}_", dir=str(final_resolved.parent))
            )
            try:
                touch_rels = sorted(old_owned | new_owned | {manifest_name})
                backed_up: list[str] = []
                existed_before: set[str] = set()
                for rel in touch_rels:
                    cur_p = (final_resolved / rel).resolve()
                    if not cur_p.is_relative_to(final_resolved):
                        raise RuntimeError(f"Refusing path outside output directory: {rel!r}")
                    if cur_p.is_file():
                        existed_before.add(rel)
                        bk_p = backup_dir / rel
                        bk_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cur_p, bk_p)
                        backed_up.append(rel)

                try:
                    for stale_rel in sorted(old_owned - new_owned):
                        cand = (final_resolved / stale_rel).resolve()
                        if cand.is_relative_to(final_resolved) and cand.is_file():
                            cand.unlink()

                    for rel in sorted(new_owned):
                        src = stage_dir / rel
                        dst = (final_resolved / rel).resolve()
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(src, dst)
                    os.replace(stage_dir / manifest_name, final_resolved / manifest_name)
                except BaseException:
                    for rel in sorted((new_owned | {manifest_name}) - existed_before):
                        cand = (final_resolved / rel).resolve()
                        if cand.is_relative_to(final_resolved) and cand.is_file():
                            try:
                                cand.unlink()
                            except OSError:
                                pass
                    for rel in backed_up:
                        bk_p = backup_dir / rel
                        dst = (final_resolved / rel).resolve()
                        if bk_p.is_file():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(bk_p, dst)
                    raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
