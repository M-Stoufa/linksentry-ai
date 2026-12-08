"""Create, verify, retain, and restore-test SQLite database backups.

Live backups use SQLite's online backup API, never a filesystem copy. The API
reads a consistent snapshot even while the application keeps writing, including
when the source database is in WAL mode.

Fresh backups are written to a private temporary file, verified with
``PRAGMA integrity_check`` and the application schema, fsynced, and only then
atomically renamed into place. Retention removes only automatic
``linksentry-auto-*.db`` files; manual ``predictions-*.db`` backups are never
pruned.

``verify_backup`` itself remains read-only. It opens a candidate with SQLite URI
``mode=ro&immutable=1`` so it cannot create ``-wal`` or ``-shm`` sidecars, and it
rejects a backup that already has sidecars because such a backup is not
self-contained.

``restore_test`` copies a verified backup into a temporary directory, verifies
the copy again, and reads the application tables. It never writes next to the
source backup or to the live database.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG

REQUIRED_TABLES = ("models", "predictions")
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
BACKUP_PREFIX = "linksentry-auto-"
MANUAL_PREFIX = "predictions-"
BACKUP_SUFFIX = ".db"
DEFAULT_KEEP = 14
BACKUP_NAME_RE = re.compile(r"^linksentry-auto-(\d{8}T\d{6})Z(?:-(\d+))?\.db$")


class BackupError(RuntimeError):
    """Base class for backup creation, verification, and retention failures."""


class BackupVerificationError(BackupError):
    """Raised when a candidate backup is missing, empty, invalid, or incomplete."""


class BackupOperationError(BackupError):
    """Raised when a backup cannot be created or retained safely."""


@dataclass(frozen=True)
class BackupResult:
    """A completed backup and the stale automatic backups removed after it."""

    path: Path
    deleted: tuple[Path, ...] = ()


@dataclass(frozen=True)
class RestoreReport:
    """Row counts read from a restored temporary copy."""

    predictions: int
    models: int


def verify_backup(path: Path) -> None:
    """Validate a candidate backup without creating or modifying it."""
    candidate = Path(path)

    try:
        info = candidate.lstat()
    except OSError as exc:
        raise BackupVerificationError(
            f"backup is not an existing regular file: {candidate}"
        ) from exc

    if S_ISLNK(info.st_mode):
        raise BackupVerificationError(f"backup must not be a symlink: {candidate}")
    if not S_ISREG(info.st_mode):
        raise BackupVerificationError(f"backup is not a regular file: {candidate}")
    if info.st_size == 0:
        raise BackupVerificationError(f"backup is empty: {candidate}")

    for suffix in SIDECAR_SUFFIXES:
        sidecar = candidate.with_name(candidate.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise BackupVerificationError(
                f"backup has a sidecar file, use a standalone backup: {sidecar}"
            )

    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise BackupVerificationError(f"backup cannot be resolved: {exc}") from exc

    uri = resolved.as_uri() + "?mode=ro&immutable=1"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except (OSError, sqlite3.Error) as exc:
        raise BackupVerificationError(f"backup cannot be opened read-only: {exc}") from exc

    try:
        connection.execute("PRAGMA query_only = ON;")
        result = connection.execute("PRAGMA integrity_check;").fetchone()
        if result is None or result[0] != "ok":
            raise BackupVerificationError(f"backup failed integrity_check: {result!r}")
        for table in REQUIRED_TABLES:
            row = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?;",
                (table,),
            ).fetchone()
            if row is None:
                raise BackupVerificationError(f"backup is missing required table: {table}")
    except sqlite3.Error as exc:
        raise BackupVerificationError(f"backup cannot be read: {exc}") from exc
    finally:
        connection.close()


def create_backup(
    source: Path,
    backup_dir: Path,
    *,
    keep: int | None = None,
    now: datetime | None = None,
    manual: bool = False,
) -> BackupResult:
    """Create and verify a consistent backup using SQLite's backup API.

    The source is opened read/write but ``PRAGMA query_only`` prevents
    application writes; read/write is needed so SQLite can use WAL shared-memory
    state while the application is running. This may create or reuse ``-wal``
    and ``-shm`` sidecars next to a live WAL source, but it does not change
    application rows. The destination is a fresh private file in ``backup_dir``.
    If ``keep`` is supplied, automatic backups beyond that count are removed
    only after the new backup has been verified and renamed. ``manual=True``
    names the file ``predictions-*.db`` and never applies retention.
    """
    if keep is not None and keep < 1:
        raise BackupOperationError("retention count must be at least 1")
    if manual and keep is not None:
        raise BackupOperationError("manual backups cannot use automatic retention")

    source_path = _existing_regular_file(Path(source), "source database")
    directory = _existing_or_new_directory(Path(backup_dir))
    prefix = MANUAL_PREFIX if manual else BACKUP_PREFIX
    final_path = _next_backup_path(directory, now, prefix)

    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{final_path.name}.",
            suffix=".partial",
            dir=directory,
        )
    except OSError as exc:
        raise BackupOperationError(f"cannot create temporary backup in {directory}: {exc}") from exc
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        source_connection = sqlite3.connect(
            source_path.resolve(strict=True).as_uri() + "?mode=rw",
            uri=True,
        )
        try:
            destination_connection = sqlite3.connect(temporary_path)
            try:
                source_connection.execute("PRAGMA query_only = ON;")
                source_connection.backup(destination_connection)
            finally:
                destination_connection.close()
        finally:
            source_connection.close()

        verify_backup(temporary_path)
        os.chmod(temporary_path, 0o600)
        _fsync_file(temporary_path)
        os.replace(temporary_path, final_path)
        _fsync_directory(directory)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise

    deleted = prune_backups(directory, keep) if keep is not None else ()
    return BackupResult(path=final_path, deleted=deleted)


def prune_backups(backup_dir: Path, keep: int) -> tuple[Path, ...]:
    """Delete only stale ``linksentry-auto-*.db`` files, keeping the newest.

    Manual ``predictions-*.db`` files, symlinks, directories, and unrelated
    files are ignored. ``keep`` must be at least 1 so retention can never remove
    the newest backup.
    """
    if keep < 1:
        raise BackupOperationError("retention count must be at least 1")

    directory = _existing_regular_directory(Path(backup_dir), "backup directory")
    candidates: list[Path] = []
    for entry in directory.iterdir():
        if BACKUP_NAME_RE.fullmatch(entry.name) is None:
            continue
        try:
            info = entry.lstat()
        except OSError:
            continue
        if S_ISLNK(info.st_mode) or not S_ISREG(info.st_mode):
            continue
        candidates.append(entry)

    candidates.sort(key=_backup_sort_key, reverse=True)
    stale = candidates[keep:]
    for path in stale:
        try:
            path.unlink()
        except OSError as exc:
            raise BackupOperationError(f"cannot remove stale backup {path}: {exc}") from exc
    return tuple(stale)


def restore_test(backup: Path, *, work_dir: Path | None = None) -> RestoreReport:
    """Copy a verified backup to a temporary directory and read it back.

    The source backup is verified before and after the copy is made. The copy,
    not the source, is opened read-only for row counts, and the temporary
    directory is removed automatically.
    """
    source = Path(backup)
    verify_backup(source)

    with tempfile.TemporaryDirectory(prefix="linksentry-restore-", dir=work_dir) as temporary:
        restored = Path(temporary) / "restored.db"
        shutil.copy2(source, restored)
        verify_backup(restored)
        predictions, models = _read_counts(restored)

    return RestoreReport(predictions=predictions, models=models)


def _read_counts(path: Path) -> tuple[int, int]:
    uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        connection.execute("PRAGMA query_only = ON;")
        predictions = connection.execute("SELECT COUNT(*) FROM predictions;").fetchone()
        models = connection.execute("SELECT COUNT(*) FROM models;").fetchone()
        if predictions is None or models is None:
            raise BackupOperationError(f"cannot read row counts from restored backup: {path}")
        return int(predictions[0]), int(models[0])
    except sqlite3.Error as exc:
        raise BackupOperationError(f"cannot read restored backup {path}: {exc}") from exc
    finally:
        connection.close()


def _existing_regular_file(path: Path, label: str) -> Path:
    try:
        info = path.lstat()
    except OSError as exc:
        raise BackupOperationError(f"{label} is not an existing regular file: {path}") from exc
    if S_ISLNK(info.st_mode):
        raise BackupOperationError(f"{label} must not be a symlink: {path}")
    if not S_ISREG(info.st_mode):
        raise BackupOperationError(f"{label} is not a regular file: {path}")
    if info.st_size == 0:
        raise BackupOperationError(f"{label} is empty: {path}")
    return path


def _existing_regular_directory(path: Path, label: str) -> Path:
    try:
        info = path.lstat()
    except OSError as exc:
        raise BackupOperationError(f"{label} is not an existing directory: {path}") from exc
    if S_ISLNK(info.st_mode):
        raise BackupOperationError(f"{label} must not be a symlink: {path}")
    if not S_ISDIR(info.st_mode):
        raise BackupOperationError(f"{label} is not a directory: {path}")
    return path


def _existing_or_new_directory(path: Path) -> Path:
    if path.exists() or path.is_symlink():
        return _existing_regular_directory(path, "backup directory")
    try:
        path.mkdir(mode=0o700, parents=True)
    except OSError as exc:
        raise BackupOperationError(f"cannot create backup directory {path}: {exc}") from exc
    return path


def _backup_sort_key(path: Path) -> tuple[str, int]:
    match = BACKUP_NAME_RE.fullmatch(path.name)
    if match is None:
        return ("", 0)
    return (match.group(1), int(match.group(2) or 0))


def _next_backup_path(directory: Path, now: datetime | None, prefix: str = BACKUP_PREFIX) -> Path:
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    stamp = moment.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    base = f"{prefix}{stamp}"
    candidate = directory / f"{base}{BACKUP_SUFFIX}"
    sequence = 1
    while candidate.exists() or candidate.is_symlink():
        candidate = directory / f"{base}-{sequence}{BACKUP_SUFFIX}"
        sequence += 1
    return candidate


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _usage() -> int:
    print(
        "usage: python -m phishing_url_detector.backup "
        "verify <database> | create --source <database> --backup-dir <directory> "
        "[--keep N] [--manual] | restore-test <backup> [--work-dir <directory>]",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    """CLI: verify, create, or restore-test a backup; never change live rows."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        return _usage()

    commands = {"verify", "create", "restore-test"}
    if arguments[0] not in commands:
        # Preserve the original single-argument verification interface.
        if len(arguments) != 1:
            return _usage()
        arguments = ["verify", arguments[0]]

    parser = argparse.ArgumentParser(prog="python -m phishing_url_detector.backup")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser("verify", help="read-only backup verification")
    verify_parser.add_argument("path", type=Path)

    create_parser = subparsers.add_parser("create", help="create and verify a backup")
    create_parser.add_argument("--source", type=Path, required=True)
    create_parser.add_argument("--backup-dir", type=Path, required=True)
    create_parser.add_argument(
        "--keep",
        type=int,
        default=None,
        help=f"retain the newest N automatic backups (default {DEFAULT_KEEP})",
    )
    create_parser.add_argument(
        "--manual",
        action="store_true",
        help="write predictions-*.db and skip automatic retention",
    )

    restore_parser = subparsers.add_parser(
        "restore-test", help="verify a backup through a temporary restored copy"
    )
    restore_parser.add_argument("path", type=Path)
    restore_parser.add_argument("--work-dir", type=Path)

    parsed = parser.parse_args(arguments)

    try:
        if parsed.command == "verify":
            verify_backup(parsed.path)
            print("BACKUP OK")
        elif parsed.command == "create":
            keep = None
            if not parsed.manual:
                keep = DEFAULT_KEEP if parsed.keep is None else parsed.keep
            result = create_backup(
                parsed.source,
                parsed.backup_dir,
                keep=keep,
                manual=parsed.manual,
            )
            print(f"BACKUP CREATED: {result.path}")
            if parsed.manual:
                print("RETENTION: not applied to manual backup")
            else:
                print(f"RETENTION: deleted {len(result.deleted)} stale automatic backup(s)")
        else:
            report = restore_test(parsed.path, work_dir=parsed.work_dir)
            print(
                f"RESTORE TEST OK: {report.predictions} prediction(s), {report.models} model row(s)"
            )
    except BackupVerificationError as exc:
        print(f"BACKUP REJECTED: {exc}", file=sys.stderr)
        return 1
    except (BackupError, OSError, sqlite3.Error) as exc:
        print(f"BACKUP FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
