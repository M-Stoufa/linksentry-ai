import sqlite3
from pathlib import Path

import pytest

from phishing_url_detector.backup import BackupVerificationError, main, verify_backup

SCHEMA = """
CREATE TABLE models (id INTEGER PRIMARY KEY, version TEXT NOT NULL);
CREATE TABLE predictions (id INTEGER PRIMARY KEY, model_id INTEGER NOT NULL);
"""


def _create_db(path: Path, schema: str, *, wal: bool = False) -> None:
    connection = sqlite3.connect(path)
    try:
        if wal:
            connection.execute("PRAGMA journal_mode = WAL;")
        connection.executescript(schema)
        connection.commit()
    finally:
        connection.close()


def test_nonexistent_backup_is_rejected_without_creating_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.db"

    with pytest.raises(BackupVerificationError):
        verify_backup(missing)
    assert not missing.exists()

    assert main([str(missing)]) == 1
    assert not missing.exists()
    assert "BACKUP REJECTED" in capsys.readouterr().err


def test_empty_backup_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.db"
    empty.touch()

    with pytest.raises(BackupVerificationError, match="empty"):
        verify_backup(empty)
    assert empty.stat().st_size == 0


def test_valid_backup_is_accepted(tmp_path: Path) -> None:
    valid = tmp_path / "valid.db"
    _create_db(valid, SCHEMA)

    verify_backup(valid)
    assert main([str(valid)]) == 0


def test_wal_mode_backup_is_verified_without_creating_sidecars(tmp_path: Path) -> None:
    valid = tmp_path / "wal.db"
    _create_db(valid, SCHEMA, wal=True)
    assert not (tmp_path / "wal.db-wal").exists()
    assert not (tmp_path / "wal.db-shm").exists()

    verify_backup(valid)

    assert not (tmp_path / "wal.db-wal").exists()
    assert not (tmp_path / "wal.db-shm").exists()


def test_backup_with_sidecar_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "sidecar.db"
    _create_db(path, SCHEMA)
    (tmp_path / "sidecar.db-wal").touch()

    with pytest.raises(BackupVerificationError, match="sidecar"):
        verify_backup(path)


def test_symlink_backup_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "real.db"
    _create_db(path, SCHEMA)
    link = tmp_path / "link.db"
    try:
        link.symlink_to(path)
    except OSError:
        pytest.skip("symlinks are not available on this platform")

    with pytest.raises(BackupVerificationError, match="symlink"):
        verify_backup(link)


def test_backup_without_predictions_table_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unrelated.db"
    _create_db(path, "CREATE TABLE models (id INTEGER PRIMARY KEY)")

    with pytest.raises(BackupVerificationError, match="predictions"):
        verify_backup(path)


def test_backup_without_models_table_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "partial.db"
    _create_db(path, "CREATE TABLE predictions (id INTEGER PRIMARY KEY)")

    with pytest.raises(BackupVerificationError, match="models"):
        verify_backup(path)


def test_non_sqlite_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "junk.db"
    path.write_text("not a sqlite database", encoding="utf-8")

    with pytest.raises(BackupVerificationError):
        verify_backup(path)
