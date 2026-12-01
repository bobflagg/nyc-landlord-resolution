"""cluster_gated: the two vetoes, and the decisions a trace records."""
import pandas as pd
import pytest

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


# --- configurable hub-address masking ---------------------------------------------------------

def _mask_frames():
    df = pd.DataFrame({"unique_id": ["u1", "u2", "u3", "u4"], "name_normalized": list("ABCD"),
                       "biz_house": ["1", "2", "3", "4"], "biz_street": ["A ST", "B ST", "C ST", "D ST"],
                       "biz_street_norm": ["A", "B", "C", "D"], "biz_zip": ["10001"] * 4,
                       "biz_apt_num": [None] * 4})
    degrees = pd.DataFrame({"biz_house": ["1", "2", "3", "4"], "biz_street_norm": ["A", "B", "C", "D"],
                            "addr_degree": [40, 25, 10, 3]})
    return df, degrees


def _masked_ids(df, degrees, cutoff):
    out = ss._mask_aggregators(df, degrees, cutoff)
    return set(out.loc[out["biz_house"].isna(), "unique_id"])


def test_mask_hubs_off_leaves_addresses_and_ignores_cutoff():
    df, degrees = _mask_frames()
    for bad in (0, -3, 2.5, True, None):                  # never validated when masking is off
        trace = {}
        out = ss._mask_aggregators(df, degrees, bad, trace=trace, mask_hubs=False)
        pd.testing.assert_frame_equal(out, df)
        assert out is not df
        assert list(trace["address_masked"].columns) == ["unique_id", "addr_degree"]
        assert trace["address_masked"].empty


def test_mask_hubs_off_does_not_use_sample_degrees():
    df, _ = _mask_frames()
    df["name_normalized"] = "SAME"
    out = ss._mask_aggregators(df, None, 1, mask_hubs=False)    # addr_degrees=None must not mask
    pd.testing.assert_frame_equal(out, df)


def test_cutoff_changes_the_masked_set_and_boundary_is_strict():
    df, degrees = _mask_frames()
    assert _masked_ids(df, degrees, 25) == {"u1"}              # degree == cutoff (u2 = 25) is not masked
    assert _masked_ids(df, degrees, 24) == {"u1", "u2"}
    assert _masked_ids(df, degrees, 5) == {"u1", "u2", "u3"}
    assert _masked_ids(df, degrees, 40) == set()


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "25", None])
def test_invalid_cutoff_raises_when_masking(bad):
    df, degrees = _mask_frames()
    with pytest.raises(ValueError):
        ss._mask_aggregators(df, degrees, bad)


def test_default_call_matches_explicit_25():
    df, degrees = _mask_frames()
    trace_a, trace_b = {}, {}
    a = ss._mask_aggregators(df, degrees, ss.AGGREGATOR_DEGREE, trace=trace_a)
    b = ss._mask_aggregators(df, degrees, 25, trace=trace_b, mask_hubs=True)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(trace_a["address_masked"], trace_b["address_masked"])
