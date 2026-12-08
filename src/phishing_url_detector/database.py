"""SQLite persistence for predictions and model metadata."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
import sklearn

from phishing_url_detector.artifact import Model, RFModel
from phishing_url_detector.features import FEATURE_SCHEMA_VERSION

logger = logging.getLogger(__name__)

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA busy_timeout = 5000;

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE,
    algorithm TEXT NOT NULL,
    threshold REAL NOT NULL,
    low_band REAL NOT NULL,
    high_band REAL NOT NULL,
    feature_schema TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    scikit_learn_version TEXT,
    trained_at TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    artifact_sha256 TEXT,
    created_at INTEGER NOT NULL DEFAULT (strftime('%s', 'now'))
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,
    url_redacted TEXT NOT NULL,
    registrable_domain TEXT,
    prediction TEXT NOT NULL,
    model_score REAL NOT NULL,
    band TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    client_ip TEXT,
    explanation_status TEXT,
    explanation_text TEXT,
    explanation_provider TEXT,
    explanation_model TEXT,
    explanation_error TEXT,
    created_at INTEGER NOT NULL DEFAULT (strftime('%s', 'now')),
    FOREIGN KEY (model_id) REFERENCES models (id)
);

CREATE INDEX IF NOT EXISTS idx_predictions_model_id ON predictions (model_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_registrable_domain ON predictions (registrable_domain);
"""

# Columns added after the Phase 3 schema. CREATE TABLE IF NOT EXISTS does not
# alter an existing database, so these statements migrate older local databases.
PREDICTION_COLUMN_MIGRATIONS = (
    ("explanation_status", "ALTER TABLE predictions ADD COLUMN explanation_status TEXT"),
    ("explanation_text", "ALTER TABLE predictions ADD COLUMN explanation_text TEXT"),
    ("explanation_provider", "ALTER TABLE predictions ADD COLUMN explanation_provider TEXT"),
    ("explanation_model", "ALTER TABLE predictions ADD COLUMN explanation_model TEXT"),
    ("explanation_error", "ALTER TABLE predictions ADD COLUMN explanation_error TEXT"),
)


@dataclass(frozen=True)
class ModelRecord:
    id: int
    version: str
    algorithm: str
    threshold: float
    low_band: float
    high_band: float
    feature_schema: str
    feature_schema_version: str
    scikit_learn_version: str | None
    trained_at: str
    artifact_path: str
    artifact_sha256: str | None
    created_at: int


@dataclass(frozen=True)
class PredictionRecord:
    id: int
    model_id: int
    url_redacted: str
    registrable_domain: str | None
    prediction: str
    model_score: float
    band: str
    latency_ms: int
    client_ip: str | None
    explanation_status: str | None
    explanation_text: str | None
    explanation_provider: str | None
    explanation_model: str | None
    explanation_error: str | None
    created_at: int


class Database:
    def __init__(self, path: Path):
        self.path = path
        self._pool: asyncio.Queue[aiosqlite.Connection] | None = None
        self._pool_size = 4

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Initialize schema and migrate older local databases in place.
        async with aiosqlite.connect(self.path) as db:
            await db.executescript(SCHEMA)
            await self._migrate(db)
            await db.commit()
        # Create connection pool
        self._pool = asyncio.Queue(maxsize=self._pool_size)
        for _ in range(self._pool_size):
            conn = await aiosqlite.connect(self.path)
            conn.row_factory = aiosqlite.Row
            await self._pool.put(conn)

    @staticmethod
    async def _migrate(db: aiosqlite.Connection) -> None:
        cursor = await db.execute("PRAGMA table_info(predictions)")
        columns = {row[1] for row in await cursor.fetchall()}
        for name, statement in PREDICTION_COLUMN_MIGRATIONS:
            if name not in columns:
                await db.execute(statement)

    async def close(self) -> None:
        if self._pool:
            while not self._pool.empty():
                conn = await self._pool.get()
                await conn.close()
            self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[aiosqlite.Connection]:
        if not self._pool:
            raise RuntimeError("Database not initialized")
        conn = await self._pool.get()
        try:
            yield conn
        finally:
            await self._pool.put(conn)

    async def register_model(
        self, model: Model | RFModel, artifact_path: str, artifact_sha256: str | None = None
    ) -> int:
        async with self.connection() as db:
            cursor = await db.execute(
                """
                INSERT OR IGNORE INTO models (
                    version, algorithm, threshold, low_band, high_band,
                    feature_schema, feature_schema_version, scikit_learn_version,
                    trained_at, artifact_path, artifact_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model.version,
                    "random_forest" if isinstance(model, RFModel) else "logistic_regression",
                    model.threshold,
                    model.low,
                    model.high,
                    "url-lexical-v2",
                    FEATURE_SCHEMA_VERSION,
                    sklearn.__version__ if isinstance(model, RFModel) else None,
                    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    artifact_path,
                    artifact_sha256,
                ),
            )
            await db.commit()
            model_id = cursor.lastrowid
            if not model_id:
                lookup = await db.execute(
                    "SELECT id FROM models WHERE version = ?", (model.version,)
                )
                row = await lookup.fetchone()
                if not row:
                    raise ValueError(f"Model version {model.version} not found")
                model_id = int(row["id"])
            return model_id

    async def get_active_model(self) -> ModelRecord | None:
        async with self.connection() as db:
            cursor = await db.execute("SELECT * FROM models ORDER BY created_at DESC LIMIT 1")
            row = await cursor.fetchone()
            if not row:
                return None
            return ModelRecord(
                id=row["id"],
                version=row["version"],
                algorithm=row["algorithm"],
                threshold=row["threshold"],
                low_band=row["low_band"],
                high_band=row["high_band"],
                feature_schema=row["feature_schema"],
                feature_schema_version=row["feature_schema_version"],
                scikit_learn_version=row["scikit_learn_version"],
                trained_at=row["trained_at"],
                artifact_path=row["artifact_path"],
                artifact_sha256=row["artifact_sha256"],
                created_at=row["created_at"],
            )

    async def log_prediction(
        self,
        model_id: int,
        url_redacted: str,
        registrable_domain: str | None,
        prediction: str,
        model_score: float,
        band: str,
        latency_ms: int,
        client_ip: str | None = None,
        explanation_status: str | None = None,
        explanation_text: str | None = None,
        explanation_provider: str | None = None,
        explanation_model: str | None = None,
        explanation_error: str | None = None,
    ) -> int:
        async with self.connection() as db:
            cursor = await db.execute(
                """
                INSERT INTO predictions (
                    model_id, url_redacted, registrable_domain, prediction,
                    model_score, band, latency_ms, client_ip,
                    explanation_status, explanation_text, explanation_provider,
                    explanation_model, explanation_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_id,
                    url_redacted,
                    registrable_domain,
                    prediction,
                    model_score,
                    band,
                    latency_ms,
                    client_ip,
                    explanation_status,
                    explanation_text,
                    explanation_provider,
                    explanation_model,
                    explanation_error,
                ),
            )
            await db.commit()
            prediction_id = cursor.lastrowid
            if prediction_id is None:
                raise RuntimeError("Failed to insert prediction")
            return prediction_id

    async def get_recent_predictions(self, limit: int = 50) -> list[PredictionRecord]:
        async with self.connection() as db:
            cursor = await db.execute(
                """
                SELECT * FROM predictions
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cursor.fetchall()
            return [
                PredictionRecord(
                    id=row["id"],
                    model_id=row["model_id"],
                    url_redacted=row["url_redacted"],
                    registrable_domain=row["registrable_domain"],
                    prediction=row["prediction"],
                    model_score=row["model_score"],
                    band=row["band"],
                    latency_ms=row["latency_ms"],
                    client_ip=row["client_ip"],
                    explanation_status=row["explanation_status"],
                    explanation_text=row["explanation_text"],
                    explanation_provider=row["explanation_provider"],
                    explanation_model=row["explanation_model"],
                    explanation_error=row["explanation_error"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    async def get_prediction_stats(self) -> dict[str, Any]:
        async with self.connection() as db:
            cursor = await db.execute(
                """
                SELECT
                    COUNT(*) as total,
                    COALESCE(
                        SUM(CASE WHEN prediction = 'phishing' THEN 1 ELSE 0 END), 0
                    ) as phishing_count,
                    COALESCE(
                        SUM(CASE WHEN prediction = 'legitimate' THEN 1 ELSE 0 END), 0
                    ) as legitimate_count,
                    AVG(latency_ms) as avg_latency_ms,
                    MAX(created_at) as latest_created_at,
                    MIN(created_at) as earliest_created_at
                FROM predictions
                """
            )
            row = await cursor.fetchone()
            return dict(row) if row else {}


# Global database instance
_db: Database | None = None


async def get_database(db_path: Path) -> Database:
    global _db
    if _db is None:
        _db = Database(db_path)
        await _db.initialize()
    return _db


async def close_database() -> None:
    global _db
    if _db:
        await _db.close()
        _db = None
