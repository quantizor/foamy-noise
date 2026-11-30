from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path
from typing import Any

try:
    from foamy_noise import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import protocol_config as pc

RAW_ARTIFACT_SUFFIXES = (".jsonl.gz", ".jsonl", ".json.gz", ".meta.json", ".json")
MANIFEST_NAME = "MANIFEST.json"
HASH_CHUNK_BYTES = 1024 * 1024


def is_raw_artifact_file(path: Path) -> bool:
    name = path.name
    if name.startswith(".") or name.endswith(".tmp"):
        return False
    return name.endswith(RAW_ARTIFACT_SUFFIXES)


def sha256_and_size_stream(stream: io.BufferedIOBase | Any) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(HASH_CHUNK_BYTES)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total


def sha256_and_size_file(path: Path) -> tuple[str, int]:
    with path.open("rb") as fh:
        return sha256_and_size_stream(fh)


def discover_raw_files(src_dir: Path) -> list[tuple[str, Path]]:
    root = src_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")
    found: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel == MANIFEST_NAME:
            continue
        if not is_raw_artifact_file(path):
            continue
        found.append((rel, path))
    found.sort(key=lambda item: item[0])
    return found


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def pack_directory(src_dir: Path, out_archive: Path) -> dict[str, Any]:
    src_dir = Path(src_dir).resolve()
    out_archive = Path(out_archive).resolve()
    discovered = discover_raw_files(src_dir)
    if not discovered:
        raise ValueError(f"No raw artifact files matching {RAW_ARTIFACT_SUFFIXES} found under {src_dir}")

    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for rel, full_path in discovered:
        digest, size = sha256_and_size_file(full_path)
        entries.append({"path": rel, "bytes": size, "sha256": digest})
        total_bytes += size

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "source_dir": src_dir.name,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    out_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = out_archive.with_name(f".{out_archive.name}.{os.getpid()}.tmp")
    try:
        with tarfile.open(tmp_archive, mode="w:gz") as tf:
            manifest_info = tarfile.TarInfo(name=MANIFEST_NAME)
            manifest_info.size = len(manifest_bytes)
            tf.addfile(manifest_info, io.BytesIO(manifest_bytes))
            for rel, full_path in discovered:
                tf.add(full_path, arcname=rel, recursive=False)
        os.replace(tmp_archive, out_archive)
    except BaseException:
        if tmp_archive.exists():
            tmp_archive.unlink()
        raise

    archive_sha256, archive_bytes = sha256_and_size_file(out_archive)
    manifest_sidecar = Path(f"{out_archive}.manifest.json")
    sha_sidecar = Path(f"{out_archive}.sha256")
    _write_text_atomic(manifest_sidecar, manifest_bytes.decode("utf-8"))
    _write_text_atomic(sha_sidecar, f"{archive_sha256}  {out_archive.name}\n")

    return {
        "archive": str(out_archive),
        "manifest_sidecar": str(manifest_sidecar),
        "sha256_sidecar": str(sha_sidecar),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_sha256,
    }


def _normalize_member_name(name: str) -> str:
    cleaned = name.lstrip("./")
    return cleaned


def _validate_manifest_structure(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    files = manifest.get("files")
    if not isinstance(files, list):
        return ["manifest 'files' field is missing or not a list"]
    if manifest.get("file_count") != len(files):
        errors.append(f"manifest file_count={manifest.get('file_count')} != len(files)={len(files)}")
    expected_total = sum(int(entry["bytes"]) for entry in files if isinstance(entry, dict) and "bytes" in entry)
    if manifest.get("total_bytes") != expected_total:
        errors.append(f"manifest total_bytes={manifest.get('total_bytes')} != sum(bytes)={expected_total}")
    return errors


def _verify_directory(target_dir: Path, manifest: dict[str, Any]) -> list[str]:
    errors = _validate_manifest_structure(manifest)
    if errors:
        return errors
    root = target_dir.resolve()
    for entry in manifest["files"]:
        rel = entry["path"]
        expected_bytes = int(entry["bytes"])
        expected_sha = str(entry["sha256"])
        full = (root / rel).resolve()
        try:
            full.relative_to(root)
        except ValueError:
            errors.append(f"path escapes target directory: {rel}")
            continue
        if not full.is_file():
            errors.append(f"missing file: {rel}")
            continue
        actual_sha, actual_bytes = sha256_and_size_file(full)
        if actual_bytes != expected_bytes:
            errors.append(f"byte count mismatch for {rel}: actual={actual_bytes} expected={expected_bytes}")
        if actual_sha != expected_sha:
            errors.append(f"sha256 mismatch for {rel}: actual={actual_sha} expected={expected_sha}")
    return errors


def _verify_archive(archive_path: Path, manifest_path: Path | None) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    sha_sidecar = Path(f"{archive_path}.sha256")
    if sha_sidecar.is_file():
        recorded = sha_sidecar.read_text(encoding="utf-8").strip().split()[0]
        actual_archive_sha, _ = sha256_and_size_file(archive_path)
        if actual_archive_sha != recorded:
            errors.append(
                f"archive sha256 mismatch against {sha_sidecar.name}: actual={actual_archive_sha} expected={recorded}"
            )

    manifest: dict[str, Any] | None = None
    if manifest_path is not None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    seen: dict[str, tuple[str, int]] = {}
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = _normalize_member_name(member.name)
            fh = tf.extractfile(member)
            if fh is None:
                errors.append(f"cannot read archive member: {name}")
                continue
            if name == MANIFEST_NAME:
                raw_manifest = fh.read()
                if manifest is None:
                    manifest = json.loads(raw_manifest.decode("utf-8"))
                continue
            if name in seen:
                errors.append(f"duplicate archive member: {name}")
                continue
            seen[name] = sha256_and_size_stream(fh)

    if manifest is None:
        return None, errors + [f"no {MANIFEST_NAME} found inside {archive_path} and no --manifest supplied"]

    errors.extend(_validate_manifest_structure(manifest))
    if not isinstance(manifest.get("files"), list):
        return manifest, errors

    for entry in manifest["files"]:
        rel = entry["path"]
        expected_bytes = int(entry["bytes"])
        expected_sha = str(entry["sha256"])
        if rel not in seen:
            errors.append(f"missing archive member: {rel}")
            continue
        actual_sha, actual_bytes = seen[rel]
        if actual_bytes != expected_bytes:
            errors.append(f"byte count mismatch for {rel}: actual={actual_bytes} expected={expected_bytes}")
        if actual_sha != expected_sha:
            errors.append(f"sha256 mismatch for {rel}: actual={actual_sha} expected={expected_sha}")
    expected_paths = {entry["path"] for entry in manifest["files"]}
    for extra_rel in sorted(set(seen) - expected_paths):
        errors.append(f"unexpected extra archive member: {extra_rel}")
    return manifest, errors


def verify_target(target: Path, manifest_path: Path | None = None) -> tuple[bool, dict[str, Any] | None, list[str]]:
    target = Path(target)
    if not target.exists():
        return False, None, [f"target does not exist: {target}"]
    if manifest_path is not None and not Path(manifest_path).is_file():
        return False, None, [f"manifest file does not exist: {manifest_path}"]

    if target.is_dir():
        mpath = Path(manifest_path) if manifest_path is not None else target / MANIFEST_NAME
        if not mpath.is_file():
            return False, None, [f"manifest file not found at {mpath}"]
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        errors = _verify_directory(target, manifest)
        return len(errors) == 0, manifest, errors

    manifest, errors = _verify_archive(target, Path(manifest_path) if manifest_path is not None else None)
    return len(errors) == 0, manifest, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pack and SHA-256 verify 100% raw rev2 experiment artifacts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_pack = subparsers.add_parser("pack", help="Archive all raw JSON/JSONL/JSONL.GZ/META.JSON files with MANIFEST.json.")
    p_pack.add_argument("src_dir", type=Path, help="Directory containing raw run artifacts.")
    p_pack.add_argument("out_archive", type=Path, help="Output .tar.gz archive path.")

    p_verify = subparsers.add_parser("verify", help="Verify an archive or extracted directory against MANIFEST.json.")
    p_verify.add_argument("target", type=Path, help="Archive (.tar.gz) or directory to verify.")
    p_verify.add_argument("--manifest", type=Path, default=None, help="Optional external MANIFEST.json path.")

    args = parser.parse_args(argv)
    if args.command == "pack":
        try:
            info = pack_directory(args.src_dir, args.out_archive)
        except (OSError, ValueError) as exc:
            print(f"pack_failed error={exc}", file=sys.stderr)
            return 1
        print(
            f"packed files={info['file_count']} total_bytes={info['total_bytes']} "
            f"archive_bytes={info['archive_bytes']} sha256={info['archive_sha256']} archive={info['archive']}"
        )
        return 0

    ok, manifest, errors = verify_target(args.target, args.manifest)
    if not ok:
        for err in errors:
            print(f"verify_error {err}", file=sys.stderr)
        return 1
    file_count = manifest["file_count"] if manifest else 0
    total_bytes = manifest["total_bytes"] if manifest else 0
    print(f"verified files={file_count} total_bytes={total_bytes} target={args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
