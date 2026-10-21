"""Synthetic frames for the gate tests: no database, no Splink fit."""
import pandas as pd
import pytest


def _nodes(rows):
    cols = ["unique_id", "first_name", "last_name", "biz_house", "biz_street_norm"]
    df = pd.DataFrame(rows, columns=cols)
    df["first_initial"] = df["first_name"].str[:1]
    df["contact_kind"] = "person"
    df["name_full"] = df["first_name"] + " " + df["last_name"]
    return df


@pytest.fixture
def gate_nodes():
    return _nodes([
        ("n1", "ANNA", "ROSS", "10", "MAIN"), ("n2", "ANNA", "ROSS", "10", "MAIN"),
        ("n3", "JACOB", "GUTMAN", "5", "OAK"), ("n4", "JOSEF", "GUTMAN", "5", "OAK"),
        ("n5", "JIN", "CHEN", "1", "A"), ("n6", "JIN", "CHEN", "2", "B"), ("n7", "JIN", "CHEN", "1", "A"),
        ("n8", "PAUL", "KANE", "7", "ELM"), ("n9", "PAUL", "KANE", "7", "ELM"),
    ])


@pytest.fixture
def gate_preds():
    return pd.DataFrame([
        ("n1", "n2", 0.9995, 2),    # accepted
        ("n3", "n4", 0.9996, 0),    # first names disagree: first-name veto
        ("n5", "n6", 0.9997, 3),    # common name, different addresses: common-name veto
        ("n5", "n7", 0.9998, 3),    # common name, same address: accepted
        ("n8", "n9", 0.9500, 2),    # below the threshold: neither merged nor recorded
    ], columns=["unique_id_l", "unique_id_r", "match_probability", "gamma_first_name"])


@pytest.fixture
def name_freq():
    return pd.DataFrame([("ROSS", "A", 3), ("GUTMAN", "J", 2), ("CHEN", "J", 200), ("KANE", "P", 2),
                         ("WONG", "K", 4), ("LEE", "K", 3)], columns=["last_name", "first_initial", "identities"])


@pytest.fixture
def feedback_inputs():
    """Five same-surname pairs sharing a corporation, one outcome each."""
    ents = [("e1", "ROSS", "ANNA", "b1"), ("e2", "ROSS", "ANNE", "b2"),
            ("e3", "GUTMAN", "JACOB", "b3"), ("e4", "GUTMAN", "JOSEF", "b4"),
            ("e5", "CHEN", "JIN", "b5"), ("e6", "CHEN", "JIN", "b6"),
            ("e7", "WONG", "KEN", "b7"), ("e8", "WONG", "KEN", "b8"),
            ("e9", "LEE", "KEN", "b9"), ("e10", "LEE", "KEN", "b10")]
    df = pd.DataFrame([(u, [b]) for u, _, _, b in ents], columns=["unique_id", "bbls"])
    clusters = pd.DataFrame([(u, u, last, first[:1], first) for u, last, first, _ in ents],
                            columns=["unique_id", "cluster_id", "last_name", "first_initial", "first_name"])
    corp_df = pd.DataFrame([
        ("b1", "CENTENNIAL", 11, 1101), ("b2", "CENTENNIAL", 12, 1201),
        ("b3", "ACME", 13, 1301), ("b4", "ACME", 14, 1401),
        ("b5", "BIGCO", 15, 1501), ("b6", "BIGCO", 16, 1601),
        ("b7", "AGENT LLC", 17, 1701), ("b8", "AGENT LLC", 18, 1801),
        ("b9", "ORPHAN LLC", 19, 1901), ("b10", "ORPHAN LLC", 20, 2001),    # no degree record at all
    ], columns=["bbl", "corp", "registrationid", "registrationcontactid"])
    corp_deg = pd.DataFrame([("CENTENNIAL", 3), ("ACME", 3), ("BIGCO", 3), ("AGENT LLC", 60)],
                            columns=["corp", "degree"])
    return df, clusters, corp_df, corp_deg
