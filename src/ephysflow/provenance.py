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
import time
from typing import Any, Iterator, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

from . import __version__

_DIR_HASH_MAX_FILES = 100000
_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[str, threading.Lock] = {}
_LARGE_SHA_CACHE_MIN_BYTES = 128 * 1024 * 1024
_LARGE_SHA_CACHE_GUARD = threading.Lock()
_LARGE_SHA_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}


def full_sha256(path: str | Path, block_size: int = 16 * 1024 * 1024) -> str:
    """Compute full-content SHA-256 across 100% of file bytes (C-accelerated via hashlib.file_digest)."""
    p = Path(path)
    resolved = str(p.resolve())
    with p.open("rb") as handle:
        st_before = os.fstat(handle.fileno())
        now_ns = time.time_ns()
        racy_fresh_ns = 2_000_000_000
        cache_key: tuple[str, int, int, int, int, int] | None = None
        if int(st_before.st_size) >= _LARGE_SHA_CACHE_MIN_BYTES:
            cache_key = (
                resolved,
                int(st_before.st_dev),
                int(st_before.st_ino),
                int(st_before.st_size),
                int(st_before.st_mtime_ns),
                int(st_before.st_ctime_ns),
            )
            if now_ns - max(int(st_before.st_mtime_ns), int(st_before.st_ctime_ns)) >= racy_fresh_ns:
                with _LARGE_SHA_CACHE_GUARD:
                    cached = _LARGE_SHA_CACHE.get(cache_key)
                if cached is not None:
                    return cached
        if hasattr(hashlib, "file_digest"):
            hex_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        else:
            digest = hashlib.sha256()
            while chunk := handle.read(block_size):
                digest.update(chunk)
            hex_digest = digest.hexdigest()
        st_after = os.fstat(handle.fileno())
    if cache_key is not None:
        after_key = (
            resolved,
            int(st_after.st_dev),
            int(st_after.st_ino),
            int(st_after.st_size),
            int(st_after.st_mtime_ns),
            int(st_after.st_ctime_ns),
        )
        if after_key == cache_key and (
            time.time_ns() - max(int(st_after.st_mtime_ns), int(st_after.st_ctime_ns)) >= racy_fresh_ns
        ):
            with _LARGE_SHA_CACHE_GUARD:
                if len(_LARGE_SHA_CACHE) >= 4096:
                    _LARGE_SHA_CACHE.clear()
                _LARGE_SHA_CACHE[cache_key] = hex_digest
    return hex_digest


def _canonicalize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, Mapping):
        return {str(k): _canonicalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (set, frozenset)):
        items = [_canonicalize_for_json(x) for x in obj]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False, default=str))
    if isinstance(obj, (list, tuple)):
        return [_canonicalize_for_json(x) for x in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")) and getattr(obj, "ndim", None) == 0:
        return _canonicalize_for_json(obj.item())
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        return _canonicalize_for_json(obj.tolist())
    return str(obj)


def canonical_json_sha256(payload: Any) -> str:
    norm = _canonicalize_for_json(payload)
    raw = json.dumps(norm, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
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
    children = sorted(
        (item for item in p.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(p).as_posix(),
    )
    for child in children:
        size = int(child.stat().st_size)
        n_files += 1
        total += size
        digest.update(child.relative_to(p).as_posix().encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(size).encode("utf-8"))
        digest.update(b"\x00")
        if n_files <= _DIR_HASH_MAX_FILES:
            digest.update(full_sha256(child).encode("utf-8"))
        digest.update(b"\x00")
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
            problems.append(
                {"status": "unverifiable", "path": str(input_path), "reason": "malformed input fingerprint entry"}
            )
            continue
        current = input_fingerprint(input_path)
        if current.get("kind") == "missing":
            problems.append({"status": "missing", "path": str(input_path), "reason": "input no longer exists"})
        elif current != expected:
            problems.append(
                {"status": "changed", "path": str(input_path), "reason": "content differs from recorded fingerprint"}
            )
    decl_inputs = manifest.get("inputs")
    if not isinstance(decl_inputs, list):
        problems.append(
            {
                "status": "unverifiable",
                "path": str(p),
                "reason": "manifest lacks valid inputs list",
            }
        )
    else:
        for inp in decl_inputs:
            inp_s = str(inp)
            if inp_s not in recorded:
                problems.append(
                    {
                        "status": "unverifiable",
                        "path": inp_s,
                        "reason": "declared input missing from input_fingerprints",
                    }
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
    # Editable installs can leave an older .egg-info beside the source tree.
    if payload["packages"]["ephysflow"] != __version__:
        payload["ephysflow_distribution_version"] = payload["packages"]["ephysflow"]
        payload["packages"]["ephysflow"] = __version__
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(_canonicalize_for_json(payload), indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(p.parent),
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
        os.replace(tmp_path, p)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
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
        win_locked = False
        try:
            if fcntl is not None:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
                fcntl.flock(fd, fcntl.LOCK_EX)
            elif msvcrt is not None and os.name == "nt":  # pragma: no cover
                fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o666)
                deadline = time.monotonic() + 300.0
                while True:
                    os.lseek(fd, 0, os.SEEK_SET)
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        win_locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
            yield
        finally:
            if fd is not None:
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    elif win_locked and msvcrt is not None:  # pragma: no cover
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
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
        raw_new_extra = new_manifest.get("extra")
        if raw_new_extra is not None and not isinstance(raw_new_extra, dict):
            raise RuntimeError("Manifest 'extra' must be a JSON object")
        new_extra = raw_new_extra if isinstance(raw_new_extra, dict) else {}
        declared_owned = {str(x) for x in (new_extra.get("produced_files") or [])}
        stage_resolved = stage_dir.resolve()
        staged_files = {
            fp.relative_to(stage_dir).as_posix()
            for fp in stage_dir.rglob("*")
            if fp.is_file()
        }

        def _norm_rel_inside(raw_rel: str, root_dir: Path) -> str:
            rel_s = str(raw_rel or "").strip()
            rel_p = Path(rel_s)
            if not rel_s or rel_p.is_absolute() or ".." in rel_p.parts:
                raise RuntimeError(f"Refusing path outside output directory: {raw_rel!r}")
            rel_norm = rel_p.as_posix()
            if rel_norm in {"", "."}:
                raise RuntimeError(f"Refusing path outside output directory: {raw_rel!r}")
            cur_anc = root_dir
            for part in Path(rel_norm).parts[:-1]:
                cur_anc = cur_anc / part
                if cur_anc.is_symlink():
                    raise RuntimeError(f"Refusing symlink directory traversal in output path: {raw_rel!r}")
                if cur_anc.exists() and not cur_anc.resolve().is_relative_to(root_dir):
                    raise RuntimeError(f"Refusing path outside output directory: {raw_rel!r}")
            return rel_norm

        norm_declared_owned: set[str] = set()
        for rel in sorted(declared_owned):
            rel_n = _norm_rel_inside(rel, stage_resolved)
            cand_st = (stage_dir / rel_n).resolve()
            if not cand_st.is_relative_to(stage_resolved):
                raise RuntimeError(f"Refusing path outside output directory: {rel!r}")
            if rel_n != manifest_name and rel_n not in staged_files:
                raise RuntimeError(f"Manifest declared produced_files entry missing from stage_dir: {rel!r}")
            norm_declared_owned.add(rel_n)
        for rel in sorted(staged_files):
            rel_n = _norm_rel_inside(rel, stage_resolved)
            cand_st = (stage_dir / rel_n).resolve()
            if not cand_st.is_relative_to(stage_resolved):
                raise RuntimeError(f"Refusing path outside output directory: {rel!r}")
        new_owned = (norm_declared_owned | staged_files) - {manifest_name}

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

            raw_old_owned: set[str] = set()
            old_manifest = read_run_manifest(final_resolved / manifest_name)
            if old_manifest is not None:
                raw_old_extra = old_manifest.get("extra")
                old_extra = raw_old_extra if isinstance(raw_old_extra, dict) else {}
                if isinstance(old_extra.get("produced_files"), (list, tuple, set)):
                    raw_old_owned.update(str(x) for x in old_extra["produced_files"])
                else:
                    raw_old_owned.update(str(x) for x in legacy_owned_files)
                if isinstance(old_extra.get("output_fingerprints"), dict):
                    raw_old_owned.update(str(k) for k in old_extra["output_fingerprints"].keys())
                if isinstance(old_extra.get("figures"), (list, tuple, set)):
                    for fp in old_extra["figures"]:
                        if not isinstance(fp, (str, os.PathLike)):
                            continue
                        try:
                            p_fig = Path(fp)
                            if not p_fig.name or p_fig.name in {".", ".."}:
                                continue
                            cand_abs = (
                                (p_fig.parent.resolve() / p_fig.name)
                                if p_fig.is_absolute()
                                else ((final_resolved / p_fig).parent.resolve() / p_fig.name)
                            )
                            rel_fig = cand_abs.relative_to(final_resolved).as_posix()
                            if rel_fig and rel_fig != ".":
                                raw_old_owned.add(rel_fig)
                        except (ValueError, OSError, RuntimeError):
                            pass
            elif legacy_owned_files and (final_resolved / "recipe_summary.json").is_file():
                raw_old_owned.update(str(x) for x in legacy_owned_files)

            old_owned: set[str] = {_norm_rel_inside(rel, final_resolved) for rel in sorted(raw_old_owned)}
            new_owned = {_norm_rel_inside(rel, final_resolved) for rel in sorted(new_owned)}

            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".backup_{final_resolved.name}_", dir=str(final_resolved.parent))
            )
            backup_resolved = backup_dir.resolve()
            try:
                touch_rels = sorted(old_owned | new_owned | {manifest_name})
                backed_up: list[str] = []
                backed_up_symlinks: list[tuple[str, str]] = []
                existed_before: set[str] = set()
                for rel in touch_rels:
                    rel_n = _norm_rel_inside(rel, final_resolved)
                    cur_p = final_resolved / rel_n
                    bk_p = backup_dir / rel_n
                    if not bk_p.resolve().is_relative_to(backup_resolved):
                        raise RuntimeError(f"Refusing backup path outside backup directory: {rel!r}")
                    if cur_p.is_symlink():
                        existed_before.add(rel_n)
                        backed_up_symlinks.append((rel_n, os.readlink(cur_p)))
                    elif cur_p.is_file():
                        existed_before.add(rel_n)
                        bk_p.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cur_p, bk_p)
                        backed_up.append(rel_n)

                try:
                    for stale_rel in sorted((old_owned - new_owned) - {manifest_name}):
                        cand = final_resolved / stale_rel
                        if cand.is_symlink() or cand.is_file():
                            cand.unlink()

                    for rel in sorted(new_owned - {manifest_name}):
                        src = stage_dir / rel
                        dst = final_resolved / rel
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(src, dst)
                    os.replace(stage_dir / manifest_name, final_resolved / manifest_name)
                except BaseException:
                    for rel in sorted((new_owned | {manifest_name}) - existed_before):
                        cand = final_resolved / rel
                        if cand.is_symlink() or cand.is_file():
                            try:
                                cand.unlink()
                            except OSError:
                                pass
                    for rel in backed_up:
                        bk_p = backup_dir / rel
                        dst = final_resolved / rel
                        if bk_p.is_file():
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(bk_p, dst)
                    for rel_s, link_tgt in backed_up_symlinks:
                        dst = final_resolved / rel_s
                        if dst.is_symlink() or dst.is_file():
                            try:
                                dst.unlink()
                            except OSError:
                                pass
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.symlink(link_tgt, dst)
                        except OSError:
                            pass
                    raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
