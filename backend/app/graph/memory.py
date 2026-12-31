"""Memory on Postgres: the checkpointer (threads and pending approvals, survive restarts) and the
store (per-user preferences, shared across threads)."""

from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import get_settings

PREFS = "prefs"


def new_pool(max_size: int = 10) -> ConnectionPool:
    url = get_settings().database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    # autocommit + dict rows + no prepared statements: what the langgraph Postgres classes need
    # (None disables; 0 would prepare immediately and break behind transaction poolers)
    kwargs = {"autocommit": True, "prepare_threshold": None, "row_factory": dict_row}
    # Neon suspends an idle database and drops its connections (AdminShutdown on the next query):
    # test each connection on checkout, and retire idle ones before Neon's 5-minute suspend
    return ConnectionPool(
        url,
        min_size=1,
        max_size=max_size,
        kwargs=kwargs,
        open=True,
        check=ConnectionPool.check_connection,
        max_idle=120,
    )


get_pool = lru_cache(new_pool)  # the app's one pool


def get_checkpointer(pool: ConnectionPool | None = None) -> PostgresSaver:
    saver = PostgresSaver(pool or get_pool())
    saver.setup()  # creates/migrates its tables; idempotent
    return saver


def get_store(pool: ConnectionPool | None = None) -> PostgresStore:
    store = PostgresStore(pool or get_pool())
    store.setup()
    return store


def get_prefs(store, user_id: str) -> str:
    item = store.get((PREFS, user_id), "report")
    return item.value["text"] if item else ""


def set_prefs(store, user_id: str, text: str) -> None:
    store.put((PREFS, user_id), "report", {"text": text.strip()})
