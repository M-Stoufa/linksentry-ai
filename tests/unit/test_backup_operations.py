import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from phishing_url_detector.backup import (
    BackupOperationError,
    BackupVerificationError,
    create_backup,
    main,
    prune_backups,
    restore_test,
    verify_backup,
)

SCHEMA = """
CREATE TABLE models (id INTEGER PRIMARY KEY, version TEXT NOT NULL);
CREATE TABLE predictions (id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL);
"""


def _create_source(path: Path, *, rows: int = 3, wal: bool = True) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    if wal:
        connection.execute("PRAGMA journal_mode = WAL;")
    connection.executescript(SCHEMA)
    connection.execute("INSERT INTO models (version) VALUES ('6.0.0')")
    connection.executemany(
        "INSERT INTO predictions (model_id) VALUES (1)",
        [() for _ in range(rows)],
    )
    connection.commit()
    return connection


def _read_counts(path: Path) -> tuple[int, int]:
    uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    try:
        predictions = connection.execute("SELECT COUNT(*) FROM predictions;").fetchone()
        models = connection.execute("SELECT COUNT(*) FROM models;").fetchone()
        assert predictions is not None
        assert models is not None
        return int(predictions[0]), int(models[0])
    finally:
        connection.close()


def test_create_backup_reads_live_wal_database(tmp_path: Path) -> None:
    source = tmp_path / "live.db"
    writer = _create_source(source, rows=7)
    assert (tmp_path / "live.db-wal").exists()

    result = create_backup(
        source,
        tmp_path / "backups",
        now=datetime(2026, 12, 7, 12, 0, tzinfo=UTC),
    )
    writer.close()

    assert result.path.name == "linksentry-auto-20261207T120000Z.db"
    assert result.path.stat().st_mode & 0o777 == 0o600
    assert result.deleted == ()
    verify_backup(result.path)
    assert _read_counts(result.path) == (7, 1)
    assert not (result.path.parent / f"{result.path.name}-wal").exists()
    assert not (result.path.parent / f"{result.path.name}-shm").exists()


def test_create_backup_never_overwrites_same_timestamp(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    _create_source(source, rows=2, wal=False).close()
    moment = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)

    first = create_backup(source, tmp_path / "backups", now=moment)
    second = create_backup(source, tmp_path / "backups", now=moment)

    assert first.path != second.path
    assert first.path.name.endswith("Z.db")
    assert second.path.name.endswith("Z-1.db")
    assert first.path.exists()
    assert second.path.exists()


def test_create_backup_rejects_missing_source_without_creating_directory(
    tmp_path: Path,
) -> None:
    backup_dir = tmp_path / "backups"

    with pytest.raises(BackupOperationError, match="source database"):
        create_backup(tmp_path / "missing.db", backup_dir)

    assert not backup_dir.exists()


def test_create_backup_rejects_non_positive_retention(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    _create_source(source, wal=False).close()

    with pytest.raises(BackupOperationError, match="at least 1"):
        create_backup(source, tmp_path / "backups", keep=0)


def test_create_backup_removes_partial_file_when_verification_fails(
    tmp_path: Path,
) -> None:
    source = tmp_path / "incomplete.db"
    connection = sqlite3.connect(source)
    connection.execute("CREATE TABLE models (id INTEGER PRIMARY KEY)")
    connection.commit()
    connection.close()
    backup_dir = tmp_path / "backups"

    with pytest.raises(BackupVerificationError, match="predictions"):
        create_backup(source, backup_dir)

    assert list(backup_dir.iterdir()) == []


def test_prune_keeps_newest_automatic_backups_only(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    names = [f"linksentry-auto-2026120{day}T120000Z.db" for day in range(1, 6)]
    for name in names:
        (backup_dir / name).write_bytes(b"backup")
    manual = backup_dir / "predictions-20261201T120000Z.db"
    manual.write_bytes(b"manual")
    unrelated = backup_dir / "notes.db"
    unrelated.write_bytes(b"notes")

    deleted = prune_backups(backup_dir, keep=2)

    assert {path.name for path in deleted} == set(names[:3])
    assert {path.name for path in backup_dir.iterdir()} == {
        names[3],
        names[4],
        manual.name,
        unrelated.name,
    }


def test_prune_orders_collision_suffix_after_base_backup(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    base = backup_dir / "linksentry-auto-20261207T120000Z.db"
    collision = backup_dir / "linksentry-auto-20261207T120000Z-1.db"
    base.write_bytes(b"first")
    collision.write_bytes(b"second")

    deleted = prune_backups(backup_dir, keep=1)

    assert deleted == (base,)
    assert collision.exists()


def test_manual_backup_uses_separate_name_and_is_never_pruned(tmp_path: Path) -> None:
    source = tmp_path / "source.db"
    _create_source(source, wal=False).close()
    backup_dir = tmp_path / "backups"
    moment = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)

    manual = create_backup(source, backup_dir, manual=True, now=moment)

    assert manual.path.name == "predictions-20261207T120000Z.db"
    assert manual.deleted == ()
    for day in range(1, 4):
        create_backup(
            source,
            backup_dir,
            keep=1,
            now=moment + timedelta(days=day),
        )
    assert manual.path.exists()
    assert len(list(backup_dir.glob("linksentry-auto-*.db"))) == 1

    with pytest.raises(BackupOperationError, match="manual backups"):
        create_backup(source, backup_dir, manual=True, keep=1)


def test_prune_ignores_automatic_symlinks(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()
    target = backup_dir / "predictions-20261207T120000Z.db"
    target.write_bytes(b"manual")
    link = backup_dir / "linksentry-auto-20261207T120000Z.db"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are not available on this platform")

    assert prune_backups(backup_dir, keep=1) == ()
    assert target.exists()
    assert link.is_symlink()


def test_prune_rejects_zero_retention(tmp_path: Path) -> None:
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    with pytest.raises(BackupOperationError, match="at least 1"):
        prune_backups(backup_dir, keep=0)


def test_restore_test_uses_a_temporary_copy_without_modifying_backup(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.db"
    _create_source(source, rows=5, wal=False).close()
    backup = create_backup(source, tmp_path / "backups").path
    before = hashlib.sha256(backup.read_bytes()).hexdigest()
    work_dir = tmp_path / "restore-work"
    work_dir.mkdir()

    report = restore_test(backup, work_dir=work_dir)

    assert report.predictions == 5
    assert report.models == 1
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == before
    assert list(work_dir.iterdir()) == []


def test_restore_test_rejects_invalid_backup_without_copying(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.db"
    invalid.write_bytes(b"not a database")
    work_dir = tmp_path / "restore-work"
    work_dir.mkdir()

    with pytest.raises(BackupVerificationError):
        restore_test(invalid, work_dir=work_dir)

    assert list(work_dir.iterdir()) == []


def test_cli_create_verify_and_restore_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.db"
    _create_source(source, rows=4, wal=False).close()
    backup_dir = tmp_path / "backups"

    assert (
        main(
            [
                "create",
                "--source",
                str(source),
                "--backup-dir",
                str(backup_dir),
                "--keep",
                "2",
            ]
        )
        == 0
    )
    created = capsys.readouterr()
    backup = next(backup_dir.glob("linksentry-auto-*.db"))
    assert "BACKUP CREATED:" in created.out
    assert "deleted 0 stale automatic backup(s)" in created.out

    assert main(["verify", str(backup)]) == 0
    assert "BACKUP OK" in capsys.readouterr().out

    assert main(["restore-test", str(backup)]) == 0
    assert "RESTORE TEST OK: 4 prediction(s), 1 model row(s)" in capsys.readouterr().out


def test_cli_manual_backup_skips_retention(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.db"
    _create_source(source, rows=2, wal=False).close()
    backup_dir = tmp_path / "backups"

    assert (
        main(
            [
                "create",
                "--source",
                str(source),
                "--backup-dir",
                str(backup_dir),
                "--manual",
            ]
        )
        == 0
    )
    assert "RETENTION: not applied to manual backup" in capsys.readouterr().out
    manual = next(backup_dir.glob("predictions-*.db"))
    verify_backup(manual)


def test_cli_preserves_legacy_single_argument_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.db"
    _create_source(source, wal=False).close()

    assert main([str(source)]) == 0
    assert "BACKUP OK" in capsys.readouterr().out


def test_cli_without_arguments_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage:" in capsys.readouterr().err
