"""cluster_gated: the two vetoes, and the decisions a trace records."""
import pandas as pd

from nlr import splink_source as ss


def _groups(clusters):
    g = clusters.groupby("cluster_id")["unique_id"].apply(frozenset)
    return {x for x in g if len(x) > 1}


def test_vetoes_decide_the_clusters(gate_nodes, gate_preds, name_freq):
    out = ss.cluster_gated(gate_preds, gate_nodes, 0.999, name_freq=name_freq)
    assert _groups(out) == {frozenset({"n1", "n2"}), frozenset({"n5", "n7"})}


def test_tracing_changes_nothing(gate_nodes, gate_preds, name_freq):
    plain = ss.cluster_gated(gate_preds, gate_nodes, 0.999, name_freq=name_freq)
    trace = {}
    traced = ss.cluster_gated(gate_preds, gate_nodes, 0.999, name_freq=name_freq, trace=trace)
    pd.testing.assert_frame_equal(plain, traced)


def _decision(t, key):
    r = t.loc[key]
    return r["outcome"], (None if pd.isna(r["reason"]) else r["reason"])


def test_trace_records_every_pair_at_or_above_the_threshold(gate_nodes, gate_preds, name_freq):
    trace = {}
    ss.cluster_gated(gate_preds, gate_nodes, 0.999, name_freq=name_freq, trace=trace)
    t = trace["pairs"].set_index(["unique_id_l", "unique_id_r"])
    assert len(t) == 4 and ("n8", "n9") not in t.index                 # below threshold: not recorded
    assert _decision(t, ("n1", "n2")) == ("accepted", None)
    assert _decision(t, ("n3", "n4")) == ("rejected", "first_name_veto")
    assert _decision(t, ("n5", "n6")) == ("rejected", "common_name_veto")
    assert _decision(t, ("n5", "n7")) == ("accepted", None)
    # a vetoed pair keeps its score, so a reader can see the gate overruled it
    assert t.loc[("n3", "n4"), "match_probability"] == 0.9996
    # the common-name veto records why: a common name at different addresses
    assert t.loc[("n5", "n6"), "name_rarity"] == 200 and not t.loc[("n5", "n6"), "same_address"]
    assert t.loc[("n5", "n7"), "same_address"]


def test_trace_without_name_freq_has_no_common_name_veto(gate_nodes, gate_preds):
    trace = {}
    out = ss.cluster_gated(gate_preds, gate_nodes, 0.999, trace=trace)
    t = trace["pairs"].set_index(["unique_id_l", "unique_id_r"])
    assert t.loc[("n5", "n6"), "outcome"] == "accepted"
    assert {"n5", "n6", "n7"} <= set(out.loc[out["cluster_id"] == out.set_index("unique_id").loc["n5", "cluster_id"], "unique_id"])


def test_address_mask_trace_lists_who_was_blanked():
    df = pd.DataFrame({"unique_id": ["u1", "u2", "u3"], "name_normalized": ["A", "B", "C"],
                       "biz_house": ["1", "1", "9"], "biz_street": ["X ST", "X ST", "Y ST"],
                       "biz_street_norm": ["X", "X", "Y"], "biz_zip": ["10001"] * 3, "biz_apt_num": [None] * 3})
    degrees = pd.DataFrame({"biz_house": ["1", "9"], "biz_street_norm": ["X", "Y"], "addr_degree": [40, 3]})
    trace = {}
    masked = ss._mask_aggregators(df, degrees, 25, trace=trace)
    assert masked.loc[masked["unique_id"].isin(["u1", "u2"]), "biz_house"].isna().all()
    assert trace["address_masked"].sort_values("unique_id").to_dict("list") == {
        "unique_id": ["u1", "u2"], "addr_degree": [40.0, 40.0]}
    plain = ss._mask_aggregators(df, degrees, 25)
    pd.testing.assert_frame_equal(masked, plain)
