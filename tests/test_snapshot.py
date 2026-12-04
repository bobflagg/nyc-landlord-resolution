"""A snapshot holds only the exported columns, so they must satisfy every query."""
import duckdb

from nlr import snapshot
from nlr import splink_source as ss


def test_snapshot_columns_cover_the_queries():
    con = duckdb.connect()
    for table, cols in snapshot.TABLES.items():
        con.execute(f"CREATE TABLE {table} ({', '.join(f'{c} VARCHAR' for c in cols)})")

    ss.extract(con)
    ss.extract(con, with_sources=True)
    ss.address_degrees(con)
    ss.name_freq(con)
    ss.corp_degrees(con)
    ss.corp_owners_for(con)
    ss.corp_owners_for(con, with_sources=True)
