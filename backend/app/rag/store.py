"""pgvector-backed chunk store and the record manager that keeps it de-duplicated."""

import asyncio
import sys
from functools import lru_cache

import sqlalchemy as sa
from langchain_classic.indexes import SQLRecordManager
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine, PGVectorStore

from app.core.config import get_settings

if sys.platform == "win32":
    # shortcut: async psycopg can't run on Windows' default Proactor loop, and PGEngine's
    # background loop follows this policy. The policy API is deprecated (removed in 3.16);
    # revisit when langchain-postgres takes a loop_factory or the app runs in Docker/Linux.
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TABLE = "chunks"
# Real columns (not JSON) so the per-user filter is a plain indexed WHERE.
FILTER_COLUMNS = ["user_id", "doc_id"]


# One engine of each kind per process: each holds a connection pool, and a new one per search
# leaked pools until Postgres refused clients (trajectory eval, 2026-12-05).
@lru_cache
def sql_engine() -> sa.Engine:
    return sa.create_engine(get_settings().database_url, pool_pre_ping=True)


@lru_cache
def pg_engine() -> PGEngine:
    # pre-ping: Neon drops connections when it suspends an idle database (see app.graph.memory)
    return PGEngine.from_connection_string(url=get_settings().database_url, pool_pre_ping=True)


def get_vector_store(embeddings: Embeddings) -> PGVectorStore:
    engine = pg_engine()
    if not sa.inspect(sql_engine()).has_table(TABLE):
        engine.init_vectorstore_table(
            TABLE,
            vector_size=len(embeddings.embed_query("dimension probe")),
            metadata_columns=[Column(c, "TEXT") for c in FILTER_COLUMNS],
            id_column=Column("langchain_id", "TEXT"),  # record manager ids are sha256 hex, not UUID
        )
    return PGVectorStore.create_sync(engine, embeddings, TABLE, metadata_columns=FILTER_COLUMNS)


@lru_cache
def get_record_manager() -> SQLRecordManager:
    rm = SQLRecordManager(
        f"pgvector/{TABLE}",
        db_url=get_settings().database_url,
        engine_kwargs={"pool_pre_ping": True},
    )
    rm.create_schema()
    return rm
