"""resolve_entities / owner_index forward the hub-masking settings. ``ss`` is stubbed: no DB, no Splink."""
import pandas as pd
import pytest

from nlr import resolve as r
from nlr import splink_source as ss


@pytest.fixture
def stub(monkeypatch):
    calls = {"degrees": 0, "fit": None}
    full = pd.DataFrame({"unique_id": ["a", "b"], "contact_kind": ["person"] * 2,
                         "first_name": ["ANNA", "ANNA"], "last_name": ["ROSS"] * 2,
                         "first_initial": ["A"] * 2, "name_full": ["ANNA ROSS"] * 2,
                         "bbls": [["1"], ["2"]]})
    clusters = pd.DataFrame({"unique_id": ["a", "b"], "cluster_id": ["a", "a"]})

    def address_degrees(conn):
        calls["degrees"] += 1
        return "DEGREES"

    def fit_predict_full(train, full_df, **kw):
        calls["fit"] = kw
        return None, None

    monkeypatch.setattr(ss, "extract", lambda *a, **k: full)
    monkeypatch.setattr(ss, "address_degrees", address_degrees)
    monkeypatch.setattr(ss, "name_freq", lambda conn: None)
    monkeypatch.setattr(ss, "fit_predict_full", fit_predict_full)
    monkeypatch.setattr(ss, "cluster_gated", lambda *a, **k: clusters)
    monkeypatch.setattr(ss, "corp_owners_for", lambda *a, **k: None)
    monkeypatch.setattr(ss, "corp_degrees", lambda conn: None)
    monkeypatch.setattr(ss, "feedback_merge", ss.feedback_merge)
    return calls


def test_defaults_are_unchanged(stub):
    res = r.resolve_entities(None, feedback=False)
    assert stub["degrees"] == 1
    assert stub["fit"]["mask_hubs"] is True and stub["fit"]["aggregator_degree"] == 25
    assert stub["fit"]["addr_degrees"] == "DEGREES"
    assert res.params["mask_hubs"] is True and res.params["aggregator_degree"] == 25


def test_custom_settings_reach_fit_and_params(stub):
    res = r.resolve_entities(None, feedback=False, aggregator_degree=10)
    assert stub["fit"]["aggregator_degree"] == 10
    assert res.params["aggregator_degree"] == 10


def test_masking_off_skips_degree_query(stub):
    res = r.resolve_entities(None, feedback=False, mask_hubs=False, aggregator_degree=0)  # not validated
    assert stub["degrees"] == 0
    assert stub["fit"]["mask_hubs"] is False and stub["fit"]["addr_degrees"] is None
    assert res.params["mask_hubs"] is False


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_cutoff_fails_before_any_work(stub, bad):
    with pytest.raises(ValueError):
        r.resolve_entities(None, aggregator_degree=bad)
    assert stub["degrees"] == 0 and stub["fit"] is None


def test_owner_index_forwards_both_arguments(monkeypatch):
    seen = {}
    res = r.Resolution(identities=pd.DataFrame({"unique_id": ["a"], "name_full": ["X Y"], "bbls": [["1"]]}),
                       base_clusters=None, clusters=pd.DataFrame({"unique_id": ["a"], "cluster_id": ["a"]}),
                       excluded=None)
    monkeypatch.setattr(r, "resolve_entities", lambda conn, **kw: seen.update(kw) or res)
    assert r.owner_index(None, mask_hubs=False, aggregator_degree=7) == {("X Y", "1"): "a"}
    assert seen["mask_hubs"] is False and seen["aggregator_degree"] == 7
