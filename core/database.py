from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from core.settings import get_settings


@contextmanager
def get_db_connection() -> Iterator[psycopg.Connection]:
    """Open a connection to Postgres, ready for vector columns.

    Usage:
        with get_db_connection() as db_connection:
            db_connection.execute("SELECT 1")

    On normal exit the transaction is committed; if an exception is raised it is
    rolled back. The connection is always closed.
    """
    settings = get_settings()
    with psycopg.connect(settings.database_url) as db_connection:
        register_vector(db_connection)
        yield db_connection
