"""Database schema migration and persistence tests."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

from phishing_url_detector.artifact import Model
from phishing_url_detector.database import Database

LEGACY_PREDICTIONS_SCHEMA = """
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    url_redacted TEXT NOT NULL,
    registrable_domain TEXT,
    prediction TEXT NOT NULL,
    model_score REAL NOT NULL,
    band TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    client_ip TEXT,
    created_at INTEGER NOT NULL DEFAULT (strftime('%s', 'now')),
    FOREIGN KEY (model_id) REFERENCES models (id)
);
"""

EXPLANATION_COLUMNS = {
    "explanation_status",
    "explanation_text",
    "explanation_provider",
    "explanation_model",
    "explanation_error",
}


def _create_legacy_database(path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript(LEGACY_PREDICTIONS_SCHEMA)
        connection.execute(
            """
            INSERT INTO predictions (
                model_id, url_redacted, registrable_domain, prediction,
                model_score, band, latency_ms, client_ip
            ) VALUES (
                1, 'https://example.org/', 'example.org', 'phishing',
                0.9, 'likely_phishing', 4, NULL
            )
            """
        )


def test_initialize_migrates_legacy_prediction_columns(tmp_path: Path) -> None:
    path = tmp_path / "predictions.db"
    _create_legacy_database(path)

    async def exercise() -> None:
        database = Database(path)
        await database.initialize()
        try:
            with sqlite3.connect(path) as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(predictions)")}
            assert EXPLANATION_COLUMNS <= columns

            legacy = await database.get_recent_predictions(10)
            assert len(legacy) == 1
            assert legacy[0].explanation_status is None

            await database.log_prediction(
                model_id=1,
                url_redacted="https://example.org/login",
                registrable_domain="example.org",
                prediction="phishing",
                model_score=0.93,
                band="likely_phishing",
                latency_ms=5,
                client_ip="127.0.0.1",
                explanation_status="complete",
                explanation_text="Mock explanation.",
                explanation_provider="mock",
                explanation_model="mock-model",
                explanation_error=None,
            )

            records = await database.get_recent_predictions(10)
            assert len(records) == 2
            latest = records[0]
            assert latest.explanation_status == "complete"
            assert latest.explanation_text == "Mock explanation."
            assert latest.explanation_provider == "mock"
            assert latest.explanation_model == "mock-model"
        finally:
            await database.close()

    asyncio.run(exercise())


def test_initialize_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "predictions.db"

    async def exercise() -> None:
        first = Database(path)
        await first.initialize()
        await first.close()

        second = Database(path)
        await second.initialize()
        try:
            records = await second.get_recent_predictions(5)
            assert records == []
        finally:
            await second.close()

    asyncio.run(exercise())


def test_register_model_records_feature_schema(tmp_path: Path, model: Model) -> None:
    path = tmp_path / "predictions.db"

    async def exercise() -> None:
        database = Database(path)
        await database.initialize()
        try:
            await database.register_model(model, str(tmp_path / "model.json"))
            record = await database.get_active_model()
            assert record is not None
            assert record.feature_schema_version == "url-lexical-v2"
            assert record.scikit_learn_version is None
            assert record.algorithm == "logistic_regression"
        finally:
            await database.close()

    asyncio.run(exercise())
