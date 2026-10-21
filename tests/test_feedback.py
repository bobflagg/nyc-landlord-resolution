"""feedback_merge: the guards, and the decisions and evidence a trace records."""
import pandas as pd

from nlr import splink_source as ss


def _merged(out):
    return {frozenset(g) for _, g in out.groupby("cluster_id")["unique_id"].apply(list).items() if len(g) > 1}


def _run(inputs, name_freq, **kw):
    df, clusters, corp_df, corp_deg = inputs
    return ss.feedback_merge(df, clusters, corp_df[["bbl", "corp"]], corp_deg, name_freq=name_freq, **kw)


def test_only_the_compatible_rare_uncapped_pair_merges(feedback_inputs, name_freq):
    assert _merged(_run(feedback_inputs, name_freq)) == {frozenset({"e1", "e2"})}


def test_tracing_changes_nothing(feedback_inputs, name_freq):
    df, clusters, corp_df, corp_deg = feedback_inputs
    plain = ss.feedback_merge(df, clusters, corp_df[["bbl", "corp"]], corp_deg, name_freq=name_freq)
    traced = ss.feedback_merge(df, clusters, corp_df, corp_deg, name_freq=name_freq, trace={})
    pd.testing.assert_frame_equal(plain, traced)


def test_trace_records_each_outcome_with_its_reason(feedback_inputs, name_freq):
    df, clusters, corp_df, corp_deg = feedback_inputs
    trace = {}
    ss.feedback_merge(df, clusters, corp_df, corp_deg, name_freq=name_freq, trace=trace)
    t = trace["feedback"].set_index(["base_cluster_l", "base_cluster_r"])
    got = {k: (r.outcome, None if pd.isna(r.reason) else r.reason) for k, r in t.iterrows()}
    assert got == {
        ("e1", "e2"): ("accepted", None),
        ("e3", "e4"): ("rejected", "first_name_conflict"),
        ("e5", "e6"): ("rejected", "name_not_rare"),
        ("e7", "e8"): ("rejected", "degree_cap"),
        ("e10", "e9"): ("rejected", "degree_unknown"),     # smaller id (as a string) first; nlr drops corps with no degree record
    }
    assert t.loc[("e1", "e2"), "shared_corps"] == ["CENTENNIAL"]
    assert t.loc[("e7", "e8"), "shared_corps"] == ["AGENT LLC"]


def test_a_corp_without_a_degree_record_is_excluded_like_a_capped_one(feedback_inputs, name_freq):
    """The behaviour the trace makes visible: only corps with a known degree <= the cap take part."""
    out = _run(feedback_inputs, name_freq)
    assert frozenset({"e9", "e10"}) not in _merged(out)


def test_trace_cites_the_contacts_that_carry_the_shared_corporation(feedback_inputs, name_freq):
    df, clusters, corp_df, corp_deg = feedback_inputs
    trace = {}
    ss.feedback_merge(df, clusters, corp_df, corp_deg, name_freq=name_freq, trace=trace)
    s = trace["feedback_sources"]
    acc = s[(s["base_cluster_l"] == "e1") & (s["base_cluster_r"] == "e2")]
    assert sorted(zip(acc["bbl"], acc["registrationid"], acc["registrationcontactid"])) == [
        ("b1", 11, 1101), ("b2", 12, 1201)]


def test_trace_without_contact_columns_still_records_decisions(feedback_inputs, name_freq):
    df, clusters, corp_df, corp_deg = feedback_inputs
    trace = {}
    ss.feedback_merge(df, clusters, corp_df[["bbl", "corp"]], corp_deg, name_freq=name_freq, trace=trace)
    assert len(trace["feedback"]) == 5 and trace["feedback_sources"].empty
