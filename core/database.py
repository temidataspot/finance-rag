from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from core.settings import get_settings


@contextmanager
def get_db_connection() -> Iterator[psycopg.Connection]:
    """Open an autocommit connection to Postgres, ready for vector columns.

    Each statement commits on its own unless grouped in an explicit transaction:

        with get_db_connection() as db_connection:
            with db_connection.transaction():
                db_connection.execute(...)
                db_connection.execute(...)  # both commit together, or neither does

    Why autocommit: in psycopg's default mode the first statement silently opens a
    transaction that lasts until the connection closes, and `transaction()` blocks inside
    it become savepoints that only commit at the very end. That made batch commits in
    embed_chunks roll back on interruption. Autocommit makes every boundary explicit.
    """
    settings = get_settings()
    with psycopg.connect(settings.database_url, autocommit=True) as db_connection:
        register_vector(db_connection)
        yield db_connection
