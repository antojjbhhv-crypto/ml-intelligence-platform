"""Журнал предсказаний (SQLAlchemy 2): SQLite локально, PostgreSQL в Docker."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import DateTime, Integer, String, Text, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    endpoint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    sku_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    request_json: Mapped[str] = mapped_column(Text, nullable=False)
    response_json: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


def make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite"):
        if "///" in database_url:
            path_part = database_url.split("///", 1)[1]
            if path_part and path_part != ":memory:" and not path_part.startswith(":memory:"):
                Path(path_part).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(database_url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(database_url, pool_pre_ping=True, future=True)


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def check_db(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def write_prediction_log(
    engine: Engine,
    *,
    endpoint: str,
    sku_id: str | None,
    request_payload: dict,
    response_payload: dict,
    model_name: str,
    model_version: str,
) -> None:
    with Session(engine) as session:
        session.add(
            PredictionLog(
                endpoint=endpoint,
                sku_id=sku_id,
                request_json=json.dumps(request_payload, ensure_ascii=False, default=str),
                response_json=json.dumps(response_payload, ensure_ascii=False, default=str),
                model_name=model_name,
                model_version=model_version,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()
