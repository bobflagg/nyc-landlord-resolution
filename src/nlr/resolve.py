"""owner_index — the public resolution API.

``owner_index(conn)`` resolves HPD owner contacts into precision-first entities and returns
a plain lookup: ``(normalized owner name, bbl) -> owner_id``. All the hard, validated work
lives in :mod:`nlr.splink_source`; this just runs it and returns the mapping, so consumers
(a portfolio-clustering pipeline, an analysis) never touch Splink internals.
"""
import hashlib
import inspect
import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from . import splink_source as ss

# Clustering threshold. The stratified slice (below) is dense in same-name pairs, so the model
# scores same-name/same-address pairs confidently; 0.999 holds gold precision at ~0.996 (0
# different-surname clusters). Calibrated against the 105-record gold set.
DEFAULT_THRESHOLD = 0.999

# A thin singleton base (~1% of single-occurrence names) mixed into the training slice so u/λ
# stay calibrated to the population rather than to the dense same-name groups alone.
_BASE_HASH_PCT = 1
_gkey = lambda ln, fi: int(hashlib.md5(f"{ln}|{fi}".encode()).hexdigest()[:8], 16)


def normalize_name(s):
    """Canonical owner-name form used in the index key. Consumers MUST normalize their own
    names with this same function before looking up ``(name, bbl)``."""
    return re.sub(r"\s+", " ", s).strip().upper() if isinstance(s, str) else s


def _stratified_train(full: pd.DataFrame) -> pd.DataFrame:
    """Principled training slice: every identity in a multi-member ``(last_name,
    first_initial)`` group — every record with a potential same-name peer, across ALL
    operators — plus a thin singleton base for u/λ calibration.

    Replaces the old ~10% random hash sample. It is representative and reproducible: two
    independent draws resolve the population near-identically (validated at same-owner-pair
    Jaccard ~0.99, vs ~0.5 for an arbitrary random slice), so the resolution reflects the data,
    not which records happened to be sampled. Computed in pandas over the extracted frame (not
    SQL), so the Postgres and DuckDB paths now produce identical results — there is no longer a
    hash-function divergence between backends."""
    key = list(zip(full["last_name"].fillna(""), full["first_initial"].fillna("")))
    gsize = Counter(key)
    keep = [(gsize[k] >= 2) or (_gkey(*k) % 100 < _BASE_HASH_PCT) for k in key]
    return full[pd.Series(keep, index=full.index)].reset_index(drop=True)


@dataclass
class Resolution:
    """The full result of one resolution run (see :func:`resolve_entities`).

    ``identities`` is the extraction frame, one row per person owner-contact identity (with a
    ``sources`` column when the run captured decisions). ``base_clusters`` are the clusters before
    the feedback pass and ``clusters`` the final ones; ``cluster_id`` in both is the ``unique_id``
    of a member (a union-find root), so it identifies a cluster within one run only. ``excluded``
    holds the identities removed by ``exclude_names``. ``trace`` is ``None`` unless the run
    captured decisions; see :func:`resolve_entities`."""
    identities: pd.DataFrame
    base_clusters: pd.DataFrame
    clusters: pd.DataFrame
    excluded: pd.DataFrame
    params: dict = field(default_factory=dict)
    trace: dict | None = None


def _exclusion_key(df: pd.DataFrame) -> pd.Series:
    """Upper-cased ``"FIRST LAST"`` per identity, the form ``exclude_names`` is matched against."""
    return ((df["first_name"].fillna("").str.strip().str.upper() + " " +
             df["last_name"].fillna("").str.strip().str.upper()).str.strip())


def resolve_entities(conn, *, threshold: float = DEFAULT_THRESHOLD, feedback: bool = True,
                     seed: int = 42, exclude_names=None, capture: bool = False,
                     mask_hubs: bool = True, aggregator_degree: int = ss.AGGREGATOR_DEGREE) -> Resolution:
    """Resolve HPD person owner-contacts into precision-first entities, keeping the whole result.

    This is the one resolution pipeline: :func:`owner_index` is a thin wrapper over it. Steps:
    extract identities (one per kind, name and business address), optionally drop
    ``exclude_names``, train on the stratified slice, predict over the full population, cluster
    with both vetoes, then (if ``feedback``) merge entities that share a corporation.

    ``exclude_names`` is a collection of upper-case ``"FIRST LAST"`` keys (for example a curated
    list of mortgage-servicer officers). Matching identities are removed before training and
    before the feedback pass, so the exclusion is not undone by either.

    ``mask_hubs`` (default True) blanks the address evidence of hub addresses, those shared by
    more than ``aggregator_degree`` distinct landlords (default 25, an int >= 1; ignored when
    ``mask_hubs=False``). Precision was validated only at the default of 25: disabling masking
    or raising the cutoff can increase false merges at shared office addresses.

    ``capture=True`` records the decisions behind the clusters without changing them. Then
    ``Resolution.identities`` gains ``sources`` (the HPD contacts behind each identity, as
    ``"bbl:registrationid:registrationcontactid"``) and ``Resolution.trace`` holds:

      * ``address_masked`` — identities whose address evidence was blanked (hub addresses; empty
        when ``mask_hubs=False``);
      * ``pairs`` — every pair scored at or above ``threshold``, accepted or rejected by a veto;
      * ``feedback`` — every same-name pair of base clusters sharing a corporation, accepted or
        rejected by a guard;
      * ``feedback_sources`` — the contacts carrying those corporations (empty without feedback).

    See :func:`nlr.splink_source.cluster_gated` and :func:`nlr.splink_source.feedback_merge` for
    the exact columns. ``Resolution.params`` records the settings used."""
    if mask_hubs and (isinstance(aggregator_degree, bool) or not isinstance(aggregator_degree, int)
                      or aggregator_degree < 1):
        raise ValueError(f"aggregator_degree must be an int >= 1, got {aggregator_degree!r}")
    full = ss.extract(conn, "TRUE", with_sources=capture)
    full = full[full.contact_kind == "person"].drop_duplicates("unique_id").reset_index(drop=True)

    excluded = full.iloc[0:0]
    if exclude_names:
        hit = _exclusion_key(full).isin(set(exclude_names))
        excluded = full[hit].reset_index(drop=True)
        full = full[~hit].reset_index(drop=True)

    train = _stratified_train(full)
    degrees = ss.address_degrees(conn) if mask_hubs else None   # hub-address masking (real full-pop degrees)
    name_freq = ss.name_freq(conn)       # (surname, first-initial) rarity → common-name veto
    trace = {} if capture else None

    linker, preds = ss.fit_predict_full(train, full, addr_degrees=degrees, aggregator_degree=aggregator_degree,
                                     mask_hubs=mask_hubs, seed=seed, trace=trace)
    base = ss.cluster_gated(preds, full, threshold, name_freq=name_freq, trace=trace)

    clusters = base
    if feedback:
        # bridge same-owner offices that share a private corporate co-owner — the cross-office
        # consolidation name/address can't reach (Croman via Centennial Properties, Rashad via
        # The Andrews Organization). Guarded by corp-degree cap + name-rarity + first-name veto;
        # validated precision-safe against the owner-level gold (P 1.0, 0 cross-surname).
        corp_df = ss.corp_owners_for(conn, with_sources=capture)   # (bbl, corp) over all buildings
        corp_deg = ss.corp_degrees(conn)                           # corp -> distinct-landlord degree
        clusters = ss.feedback_merge(full, base, corp_df, corp_deg, name_freq=name_freq, trace=trace)

    feedback_params = inspect.signature(ss.feedback_merge).parameters
    params = {"threshold": threshold, "feedback": feedback, "seed": seed,
              "mask_hubs": mask_hubs, "aggregator_degree": aggregator_degree,
              "first_name_sim": ss.FIRST_NAME_SIM,
              "corp_cap": feedback_params["corp_cap"].default,
              "name_cap": feedback_params["name_cap"].default,
              "excluded": len(excluded)}
    return Resolution(identities=full, base_clusters=base, clusters=clusters, excluded=excluded,
                      params=params, trace=trace)


def owner_index(conn, *, threshold: float = DEFAULT_THRESHOLD, feedback: bool = True,
                mask_hubs: bool = True, aggregator_degree: int = ss.AGGREGATOR_DEGREE) -> dict:
    """``{(normalized name, bbl): owner_id}`` for every person owner-contact in the HPD data.

    ``owner_id`` is opaque and stable WITHIN one call (EM is stochastic → not stable across
    runs; fine for one-shot use, don't persist it). Person owners only; orgs/LLCs are
    excluded (they pass through unresolved). Runs the full population once (~1-2 min). Pass
    ``feedback=False`` to skip the shared-corporation pass. Use :func:`resolve_entities` for the
    clusters themselves or for the decisions behind them. ``mask_hubs`` / ``aggregator_degree``
    configure hub-address masking (default on, cutoff 25); precision was validated only there.
    """
    res = resolve_entities(conn, threshold=threshold, feedback=feedback,
                           mask_hubs=mask_hubs, aggregator_degree=aggregator_degree)
    return _index(res.clusters, res.identities)


def _index(clusters: pd.DataFrame, identities: pd.DataFrame) -> dict:
    # explode each entity to its (name, bbl) pairs → owner_id
    m = (clusters[["unique_id", "cluster_id"]]
         .merge(identities[["unique_id", "name_full", "bbls"]], on="unique_id")
         .explode("bbls"))
    return {(normalize_name(name), bbl): cid
            for name, bbl, cid in zip(m["name_full"], m["bbls"], m["cluster_id"])
            if isinstance(bbl, str)}


def owner_maps(res: Resolution) -> tuple:
    """``(base, final)`` lookups, each ``{(normalized name, bbl): owner_id}``, from one run.

    ``base`` is the clusters before the shared-corporation pass and ``final`` the clusters after
    it, so two keys with the same ``final`` id but different ``base`` ids were linked only by a
    shared corporation. Ids are opaque and comparable only within one :class:`Resolution`; the
    two maps share an id space (a final id is a base id), so don't compare ids across runs.
    Without ``feedback`` the two maps are equal."""
    return _index(res.base_clusters, res.identities), _index(res.clusters, res.identities)
