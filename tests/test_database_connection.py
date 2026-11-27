import pytest

from core.database import get_db_connection

pytestmark = pytest.mark.integration


def test_database_accepts_connections():
    with get_db_connection() as db_connection:
        query_result = db_connection.execute("SELECT 1").fetchone()
    assert query_result == (1,)


def test_schema_tables_exist():
    with get_db_connection() as db_connection:
        table_rows = db_connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        ).fetchall()
    existing_table_names = {table_row[0] for table_row in table_rows}
    assert {"documents", "chunks"} <= existing_table_names


def test_vector_round_trip():
    with get_db_connection() as db_connection:
        vector_row = db_connection.execute("SELECT '[1, 2, 3]'::vector").fetchone()
    assert vector_row is not None, "Query returned no rows"
    returned_vector = vector_row[0]
    assert returned_vector.to_list() == [1.0, 2.0, 3.0]
