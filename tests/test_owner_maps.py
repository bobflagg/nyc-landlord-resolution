"""owner_maps splits corporation-only links from the base clusters. No DB, no Splink."""
import pandas as pd

from nlr import owner_maps, owner_index
from nlr import resolve as r


def _res(base_ids, final_ids):
    ids = ["a", "b", "c"]
    identities = pd.DataFrame({"unique_id": ids, "name_full": ["Ann Ross", "Anne Ross", "Bo Lee"],
                               "bbls": [["1"], ["2", None], ["3"]]})
    return r.Resolution(identities=identities, excluded=identities.iloc[0:0], params={},
                        base_clusters=pd.DataFrame({"unique_id": ids, "cluster_id": base_ids}),
                        clusters=pd.DataFrame({"unique_id": ids, "cluster_id": final_ids}))


def test_corporation_only_links_differ_between_the_maps():
    base, final = owner_maps(_res(["a", "b", "c"], ["a", "a", "c"]))
    assert base == {("ANN ROSS", "1"): "a", ("ANNE ROSS", "2"): "b", ("BO LEE", "3"): "c"}
    assert final[("ANN ROSS", "1")] == final[("ANNE ROSS", "2")] == "a"
    assert final[("BO LEE", "3")] == "c"
    assert base.keys() == final.keys()


def test_maps_are_equal_without_feedback():
    base, final = owner_maps(_res(["a", "a", "c"], ["a", "a", "c"]))
    assert base == final


def test_owner_index_is_the_final_map(monkeypatch):
    res = _res(["a", "b", "c"], ["a", "a", "c"])
    monkeypatch.setattr(r, "resolve_entities", lambda conn, **kw: res)
    assert owner_index(None) == owner_maps(res)[1]
