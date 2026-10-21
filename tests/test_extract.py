"""extract(with_sources=True): which HPD contacts each identity aggregates (DuckDB, no Postgres)."""
import duckdb
import pandas as pd
import pytest

from nlr import splink_source as ss


@pytest.fixture
def conn():
    c = duckdb.connect()
    c.execute("""CREATE TABLE hpd_registrations(registrationid INT, bbl VARCHAR,
                 registrationenddate DATE, lastregistrationdate DATE)""")
    c.execute("""CREATE TABLE hpd_contacts(registrationid INT, registrationcontactid INT, type VARCHAR,
                 firstname VARCHAR, lastname VARCHAR, corporationname VARCHAR, businesshousenumber VARCHAR,
                 businessstreetname VARCHAR, businessapartment VARCHAR, businesscity VARCHAR,
                 businessstate VARCHAR, businesszip VARCHAR)""")
    c.execute("""INSERT INTO hpd_registrations VALUES
                 (1, '3000010001', '2027-01-01', '2026-01-01'),
                 (2, '3000010002', '2027-01-01', '2026-01-01'),
                 (9, '3000010001', '2020-01-01', '2019-01-01')""")        # an older registration: ignored
    rows = [
        (1, 101, "HeadOfficer", "Anna", "Ross", None, "10", "Main St", None, "Brooklyn", "NY", "11201"),
        (2, 201, "HeadOfficer", "Anna", "Ross", None, "10", "Main St", None, "Brooklyn", "NY", "11201"),
        (1, 102, "CorporateOwner", None, None, "Ross Realty LLC", "10", "Main St", None, "Brooklyn", "NY", "11201"),
        (9, 901, "HeadOfficer", "Anna", "Ross", None, "10", "Main St", None, "Brooklyn", "NY", "11201"),
    ]
    c.executemany("INSERT INTO hpd_contacts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return c


def test_sources_are_off_by_default(conn):
    assert "sources" not in ss.extract(conn).columns


def test_sources_list_the_contacts_the_extraction_used(conn):
    plain = ss.extract(conn)
    with_src = ss.extract(conn, with_sources=True)
    # the same identities, in the same shape, plus one column
    pd.testing.assert_frame_equal(
        plain.sort_values("unique_id").reset_index(drop=True),
        with_src.drop(columns="sources").sort_values("unique_id").reset_index(drop=True))
    person = with_src[with_src["contact_kind"] == "person"].iloc[0]
    assert list(person["sources"]) == ["3000010001:1:101", "3000010002:2:201"]   # not registration 9
    org = with_src[with_src["contact_kind"] == "org"].iloc[0]
    assert list(org["sources"]) == ["3000010001:1:102"]
