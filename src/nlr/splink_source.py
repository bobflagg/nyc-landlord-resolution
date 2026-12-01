"""
SplinkSource — probabilistic record linkage for the portfolio pipeline (Stage 2).

Replaces WoW's rule-based ``landlords_with_connections`` matching with Splink
(Fellegi-Sunter). It extracts *raw* HPD owner-contact records, normalizes them
lightly, and links them into resolved landlord entities using fuzzy comparisons
+ (in the full run) term-frequency weighting -- which recovers the geocode/typo
splits the address-gated rules cannot (e.g. Croman's "4 WEST 51 STREET", a
dropped "42"; Rashad's "666 BROADAWAY").

DB-agnostic: ``extract()`` takes any psycopg2 connection -- the raw HPD tables
(``hpd_contacts`` / ``hpd_registrations``) exist in both the WoW and JustFix
databases. Linkage runs on DuckDB in-process.

Design notes:
  * Grain = one row per distinct (kind, name, raw business address) identity,
    with ``bbls`` aggregated -- so term frequency reflects name rarity, not
    portfolio size, and the fragments WoW split are preserved for Splink to link.
  * Source = raw ``hpd_contacts`` (not ``wow_landlords``): the raw components
    still carry the shared house/street/zip that Geosupport had blanked.
  * ``DISTINCT ON (bbl)`` most-recent registration kills the multi-building
    fan-out; a registration covering several BBLs spreads to each.
  * Heavy address standardization (Geosupport/libpostal) is a later step that
    *adds* columns; Splink compares raw AND standardized, so a geocode failure
    never blanks the comparison.
"""
from __future__ import annotations

import re

import pandas as pd

# The owner roles WoW keeps; agents/managers are excluded (shared across
# unrelated landlords -> false links via registered-agent addresses).
OWNER_ROLES = "{HeadOfficer,IndividualOwner,CorporateOwner,JointOwner}"


# --- dialect dispatch -------------------------------------------------------
# The extraction SQL below is authored in Postgres and stays byte-identical (the
# WoW pipeline passes a live psycopg2 connection into owner_index; that path must
# not move). The no-Postgres path (db.duckdb_conn, reading the HPD tables from
# local parquet/CSV) runs the *same* SQL through DuckDB, differing only in a
# handful of function spellings. Rather than maintain a second copy, `_read`
# detects a DuckDB connection and derives the DuckDB dialect with exact
# substitutions — all semantically identical, verified against the gold set.
def _is_duckdb(conn) -> bool:
    # duckdb's connection type is `_duckdb.DuckDBPyConnection`; psycopg2's is
    # `psycopg2.extensions.connection`. Match on the type name to be import-free.
    return type(conn).__name__ == "DuckDBPyConnection"


def _duckdb_sql(sql: str) -> str:
    """Rewrite the Postgres extraction SQL (including an injected `where`) into the
    equivalent DuckDB dialect. Each substitution is behaviour-preserving:
      * ``= ANY('{a,b}')``     (PG owner-role array literal)  -> ``IN ('a','b')``
      * ``= ANY(ARRAY[...])``  (PG array-constructor, eval)   -> ``IN (...)``
      * ``array_remove(array_agg(x), NULL)``                  -> ``list_filter(array_agg(x), ...)``
      * ``btrim(``  (PG whitespace trim)                      -> ``trim(``  (same for our 1-arg use)
      * ``hashtext(`` (PG signed hash, only in the slice)     -> ``hash(``  (DuckDB unsigned hash)
    The last two names don't exist in DuckDB / Postgres respectively; everything else
    (`DISTINCT ON`, `regexp_replace(...,'i'|'g')`, `NULLS LAST`, `md5`, ordered
    `array_agg`, `random()`) is common to both engines and passes through untouched."""
    sql = (sql
           .replace("= ANY('{HeadOfficer,IndividualOwner,CorporateOwner,JointOwner}')",
                    "IN ('HeadOfficer', 'IndividualOwner', 'CorporateOwner', 'JointOwner')")
           .replace("array_remove(array_agg(DISTINCT assoc_corp), NULL)",
                    "list_filter(array_agg(DISTINCT assoc_corp), x -> x IS NOT NULL)")
           .replace("btrim(", "trim(")
           .replace("hashtext(", "hash("))
    # `col = ANY(ARRAY['a','b'])` -> `col IN ('a','b')` (gold-slice predicates); the array
    # bodies are flat quoted literals, so a non-greedy bracket match is sufficient.
    return re.sub(r"=\s*ANY\(ARRAY\[(.*?)\]\)", r"IN (\1)", sql)


def _read(conn, sql: str) -> pd.DataFrame:
    """Run a read query on either backend, returning a DataFrame. Postgres via
    pandas; DuckDB via its native cursor over the dialect-rewritten SQL."""
    if _is_duckdb(conn):
        return conn.execute(_duckdb_sql(sql)).df()
    return pd.read_sql(sql, conn)   # no params -> LIKE '%' in `where` stays literal

# `__WHERE__` is replaced (not %-parameterized) so callers can inject a slice
# predicate over the `c.` contact alias, e.g. "random() < 0.004" or a name list.
EXTRACT_SQL = r"""
WITH chosen_reg AS (                         -- most-recent registration per BBL (no fan-out)
  SELECT DISTINCT ON (btrim(r.bbl)) btrim(r.bbl) AS bbl, r.registrationid
  FROM hpd_registrations r
  WHERE r.bbl IS NOT NULL
  ORDER BY btrim(r.bbl), r.registrationenddate DESC NULLS LAST, r.lastregistrationdate DESC NULLS LAST
),
obs AS (                                     -- one row per (bbl, qualifying owner contact)
  SELECT cr.bbl, c.type AS role, cr.registrationid AS registration_id, c.registrationcontactid AS contact_id,
    NULLIF(upper(btrim(c.firstname)),'')            AS first_name,
    NULLIF(upper(btrim(c.lastname)),'')             AS last_name,
    NULLIF(upper(btrim(c.corporationname)),'')      AS corp_name,
    NULLIF(upper(btrim(c.businesshousenumber)),'')  AS biz_house,
    NULLIF(upper(btrim(c.businessstreetname)),'')   AS biz_street,
    NULLIF(upper(btrim(c.businessapartment)),'')    AS biz_apt,
    NULLIF(upper(btrim(c.businesscity)),'')         AS biz_city,
    NULLIF(upper(btrim(c.businessstate)),'')        AS biz_state,
    NULLIF(btrim(c.businesszip),'')                 AS biz_zip
  FROM chosen_reg cr
  JOIN hpd_contacts c ON c.registrationid = cr.registrationid
  WHERE c.type = ANY('{HeadOfficer,IndividualOwner,CorporateOwner,JointOwner}')
    AND (c.firstname IS NOT NULL OR c.lastname IS NOT NULL OR c.corporationname IS NOT NULL)
    AND (c.businesshousenumber IS NOT NULL OR c.businessstreetname IS NOT NULL)
    AND length(concat(c.businesshousenumber, c.businessstreetname)) > 2
    AND (__WHERE__)
),
rec AS (
  SELECT
    CASE WHEN first_name IS NOT NULL OR last_name IS NOT NULL THEN 'person' ELSE 'org' END AS contact_kind,
    COALESCE(NULLIF(trim(concat_ws(' ', first_name, last_name)),''), corp_name)             AS name_full,
    first_name, last_name,
    CASE WHEN first_name IS NOT NULL OR last_name IS NOT NULL THEN corp_name END            AS assoc_corp,
    trim(both ' ,' from regexp_replace(
      COALESCE(NULLIF(trim(concat_ws(' ', first_name, last_name)),''), corp_name, ''),
      ',?\s*(LLC|L\.L\.C\.|INC\.?|CORP\.?|LTD\.?|L\.P\.|LLP|PLLC|P\.C\.|LP|PC)\s*$','','i')) AS name_normalized,
    biz_house, biz_street, biz_apt,
    NULLIF(regexp_replace(coalesce(biz_apt,''),'\D','','g'),'')                             AS biz_apt_num,
    biz_city, biz_state, biz_zip, bbl, role,
    bbl || ':' || CAST(registration_id AS VARCHAR) || ':' || CAST(contact_id AS VARCHAR) AS source_key
  FROM obs
)
SELECT
  md5(contact_kind||'|'||coalesce(name_full,'')||'|'||
      concat_ws('|', biz_house, biz_street, biz_apt, biz_zip, biz_city, biz_state)) AS unique_id,
  contact_kind, name_full, first_name, last_name, name_normalized,
  biz_house, biz_street, biz_apt, biz_apt_num, biz_city, biz_state, biz_zip,
  regexp_replace(biz_street,
    '\s+(STREET|ST|AVENUE|AVE|PLACE|PL|BOULEVARD|BLVD|ROAD|RD|LANE|LN|DRIVE|DR|COURT|CT|PARKWAY|PKWY|TERRACE|TER)$',
    '') AS biz_street_norm,
  left(first_name, 1)                                    AS first_initial,
  count(DISTINCT bbl)                                     AS n_bbls,
  array_agg(DISTINCT bbl ORDER BY bbl)                   AS bbls,
  array_remove(array_agg(DISTINCT assoc_corp), NULL)     AS assoc_corps__SOURCES__
FROM rec
GROUP BY contact_kind, name_full, first_name, last_name, name_normalized,
         biz_house, biz_street, biz_apt, biz_apt_num, biz_city, biz_state, biz_zip
"""

# A (house, street) shared by more than this many distinct landlords is treated as
# an aggregator/registered-agent address and its address evidence is dropped. Tuned
# for full-population degrees (WoW's MAX_ADDR_DEGREE is 50 over its node set).
AGGREGATOR_DEGREE = 25

# Columns Splink compares (scalars only; bbls/assoc_corps ride along as payload).
COMPARISON_COLS = ["unique_id", "contact_kind", "name_full", "first_name", "last_name",
                   "name_normalized", "biz_house", "biz_street", "biz_street_norm",
                   "first_initial", "biz_apt_num", "biz_zip"]


def extract(conn, where: str = "TRUE", with_sources: bool = False) -> pd.DataFrame:
    """Run the extraction, returning one row per owner-contact identity.

    ``where`` is a SQL predicate over the ``c`` contact alias used to slice the
    population (e.g. ``"random() < 0.004"``). It is trusted internal SQL, not
    user input.

    ``with_sources`` adds a ``sources`` column: the sorted distinct
    ``"bbl:registrationid:registrationcontactid"`` strings of the HPD contacts each identity
    aggregates, i.e. exactly the registration (and contact) the extraction used for each BBL.
    """
    sources = (",\n  array_agg(DISTINCT source_key ORDER BY source_key)         AS sources"
               if with_sources else "")
    return _read(conn, EXTRACT_SQL.replace("__WHERE__", where).replace("__SOURCES__", sources))


# Distinct landlords per (house, normalized street) across the WHOLE owner-contact
# population — the aggregator signal. Computed unfiltered (no slice), so masking is
# production-correct rather than depending on what happens to be in a sample. The
# street-suffix regex MUST match biz_street_norm in EXTRACT_SQL so the join lines up.
ADDR_DEGREE_SQL = r"""
SELECT h AS biz_house, s AS biz_street_norm, count(DISTINCT who) AS addr_degree
FROM (
  SELECT DISTINCT
    upper(btrim(c.firstname)) || '|' || upper(btrim(c.lastname))          AS who,
    NULLIF(upper(btrim(c.businesshousenumber)),'')                        AS h,
    regexp_replace(NULLIF(upper(btrim(c.businessstreetname)),''),
      '\s+(STREET|ST|AVENUE|AVE|PLACE|PL|BOULEVARD|BLVD|ROAD|RD|LANE|LN|DRIVE|DR|COURT|CT|PARKWAY|PKWY|TERRACE|TER)$',
      '')                                                                 AS s
  FROM hpd_contacts c
  WHERE c.type = ANY('{HeadOfficer,IndividualOwner,CorporateOwner,JointOwner}')
    AND (c.firstname IS NOT NULL OR c.lastname IS NOT NULL)
    AND (c.businesshousenumber IS NOT NULL OR c.businessstreetname IS NOT NULL)
) t
WHERE h IS NOT NULL AND s IS NOT NULL
GROUP BY h, s
"""


def address_degrees(conn) -> pd.DataFrame:
    """Full-population (house, biz_street_norm) -> distinct-landlord count. Pass to
    ``fit(addr_degrees=...)`` so the aggregator mask uses real degrees, not sample."""
    return _read(conn, ADDR_DEGREE_SQL)


# Distinct landlords per corporation name — the corp analog of address degree. A
# corp used by many unrelated landlords is a registered agent / big manager, a weak
# cross-office bridge; a private umbrella (Croman's Centennial) is used by few.
CORP_DEGREE_SQL = r"""
SELECT corp, count(DISTINCT who) AS degree
FROM (
  SELECT DISTINCT upper(btrim(c.corporationname)) AS corp,
                  upper(btrim(c.firstname)) || '|' || upper(btrim(c.lastname)) AS who
  FROM hpd_contacts c
  WHERE c.corporationname IS NOT NULL AND length(btrim(c.corporationname)) > 3
    AND (c.firstname IS NOT NULL OR c.lastname IS NOT NULL)
) t
GROUP BY corp
"""


def corp_degrees(conn) -> pd.DataFrame:
    """Full-population corp -> distinct-landlord count, to cap aggregator corps in
    the feedback merge."""
    return _read(conn, CORP_DEGREE_SQL)


# Distinct landlord identities per (last name, first initial) — name rarity. A rare
# name (Croman/Castellano/Kadden ~5-11) across offices is almost surely one person;
# a common one (Smith 25, Chen 232) might be several, so the corp-bridge — a shared
# third-party manager — must NOT merge them.
NAME_FREQ_SQL = r"""
SELECT last AS last_name, init AS first_initial, count(*) AS identities
FROM (
  SELECT DISTINCT upper(btrim(lastname)) AS last, left(upper(btrim(firstname)),1) AS init,
                  upper(btrim(firstname)) AS f, upper(btrim(businesshousenumber)) AS h,
                  upper(btrim(businessstreetname)) AS s
  FROM hpd_contacts
  WHERE lastname IS NOT NULL AND firstname IS NOT NULL
    AND type = ANY('{HeadOfficer,IndividualOwner,CorporateOwner,JointOwner}')
) t
GROUP BY last, init
"""


def name_freq(conn) -> pd.DataFrame:
    """Full-population (last name, first initial) -> distinct-identity count, to gate
    the feedback merge to rare names."""
    return _read(conn, NAME_FREQ_SQL)


# Address columns blanked when an address is an aggregator (see _mask_aggregators).
_ADDR_COLS = ["biz_house", "biz_street", "biz_street_norm", "biz_zip", "biz_apt_num"]


def _mask_aggregators(df: pd.DataFrame, addr_degrees: pd.DataFrame | None,
                      aggregator_degree: int, trace: dict | None = None,
                      mask_hubs: bool = True) -> pd.DataFrame:
    """Blank the address evidence of aggregator/registered-agent addresses.

    An address shared by many *distinct* landlords is an office building, not a
    private office; dropping its address columns leaves those records able to link
    on name only — same-name pairs still merge, different-name neighbours no longer
    do. ``addr_degrees`` (from :func:`address_degrees`) gives real full-population
    degrees; without it, degree is computed within ``df`` (sample-only).

    An address is masked when its degree is strictly above ``aggregator_degree``, which
    must be an int >= 1 (``ValueError`` otherwise). With ``mask_hubs=False`` nothing is
    masked and ``aggregator_degree`` is ignored (not validated).

    Precision was validated only at the default cutoff of 25 (``AGGREGATOR_DEGREE``).
    Disabling masking or raising the cutoff can increase false merges at shared
    office-building addresses.

    If ``trace`` is a dict, ``trace["address_masked"]`` is set to the ``unique_id`` and
    ``addr_degree`` of every record whose address evidence was blanked (an empty frame
    with those columns when ``mask_hubs=False``)."""
    if not mask_hubs:
        if trace is not None:
            trace["address_masked"] = pd.DataFrame({"unique_id": pd.Series(dtype=object),
                                                    "addr_degree": pd.Series(dtype=float)})
        return df.copy()
    if isinstance(aggregator_degree, bool) or not isinstance(aggregator_degree, int) or aggregator_degree < 1:
        raise ValueError(f"aggregator_degree must be an int >= 1, got {aggregator_degree!r}")
    d = df.copy()
    if addr_degrees is not None:
        d = d.merge(addr_degrees, on=["biz_house", "biz_street_norm"], how="left")
        d["_deg"] = d["addr_degree"].fillna(0)
        d = d.drop(columns=["addr_degree"])
    else:
        d["_deg"] = d.groupby(["biz_house", "biz_street_norm"])["name_normalized"].transform("nunique")
    masked = d["_deg"] > aggregator_degree
    if trace is not None:
        trace["address_masked"] = (d.loc[masked, ["unique_id", "_deg"]]
                                   .rename(columns={"_deg": "addr_degree"}).reset_index(drop=True))
    d.loc[masked, _ADDR_COLS] = None
    return d.drop(columns=["_deg"])


def _settings():
    """The Splink model settings — comparisons + blocking. Shared by every fit path
    so the slice-trained model transfers cleanly onto the full population."""
    import splink.comparison_library as cl
    from splink import SettingsCreator, block_on

    return SettingsCreator(
        link_type="dedupe_only",
        comparisons=[
            # Term-frequency on names: a rare "CROMAN"/"RASHAD" match counts far more
            # than a common one — the lever WoW's rules lack. TF is computed over the
            # predicted population, so predict on the full set (or a representative
            # sample), not a target-heavy slice, or every target name looks "common".
            cl.JaroWinklerAtThresholds("last_name", [0.92, 0.85]).configure(term_frequency_adjustments=True),
            cl.JaroWinklerAtThresholds("first_name", [0.92, 0.80]).configure(term_frequency_adjustments=True),
            # Component address (house Levenshtein for "4"/"424", street fuzzy for
            # "BROADWAY"/"BROADAWAY", zip exact + TF). Aggregator down-weighting is a
            # later refinement — the composite-address attempt broke merging.
            cl.LevenshteinAtThresholds("biz_house", [1, 2]),
            # Compare the *suffix-normalized* street ("WEST 21ST STREET" == "WEST 21ST")
            # so a tight fuzzy threshold still catches the common suffix gap without
            # loosening enough to fuse unrelated streets.
            cl.JaroWinklerAtThresholds("biz_street_norm", [0.92, 0.85]),
            cl.ExactMatch("biz_zip").configure(term_frequency_adjustments=True),
        ],
        # NAME-ANCHORED blocking — one rule: same last name + first initial. Landlord
        # resolution keys on the person, so a surname match is required to even *score*
        # a pair. The first-initial gate additionally stops different-first-name
        # namesakes at one address (ANDREA vs FILIPPO, DIVYA vs JAMAL); STEVE/STEVEN,
        # ZACH/ZACHARY share an initial and still merge.
        #
        # An address-only rule (block_on biz_house, biz_street_norm, first_initial) was
        # here too, but the full-population run proved it a precision hole: it scores
        # DIFFERENT-surname office-mates (JOEL BRAVER + JACOB GUTMAN at one address, same
        # initial), and a strong shared-address match overpowers the surname mismatch —
        # 2,044 clusters fused different people at population scale. Removing it zeroed
        # those out at ZERO cost to recall (Croman/Rashad/Valiotis consolidate via the
        # name rule + term-frequency; the 87-record gold P/R was unchanged). The eval's
        # rare-surname/masked-address gold could not see this failure mode. Trade-off:
        # surname-*typo* pairs are no longer candidates (the fuzzy last_name levels go
        # dead for blocking) — recover later with a typo-safe block if it proves to
        # matter, NOT by restoring the address-only rule. Never `biz_zip` alone (208M).
        blocking_rules_to_generate_predictions=[
            block_on("last_name", "first_initial"),
        ],
        retain_intermediate_calculation_columns=True,
    )


def _train_linker(d: pd.DataFrame, seed: int):
    """Construct a Linker over already-masked ``d`` and run the training passes."""
    from splink import DuckDBAPI, Linker, block_on

    linker = Linker(d[COMPARISON_COLS], _settings(), db_api=DuckDBAPI())
    # Same name + same address is ~certainly a match — a good anchor for training.
    linker.training.estimate_probability_two_random_records_match(
        [block_on("first_name", "last_name", "biz_house", "biz_street_norm")], recall=0.7)
    linker.training.estimate_u_using_random_sampling(max_pairs=2_000_000, seed=seed)
    # Two EM passes triangulate m: block on the name to learn the address weights,
    # block on the address to learn the name weights.
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("first_name", "last_name"))
    linker.training.estimate_parameters_using_expectation_maximisation(block_on("biz_house", "biz_street_norm"))
    return linker


def fit(df: pd.DataFrame, *, addr_degrees: pd.DataFrame | None = None,
        aggregator_degree: int = AGGREGATOR_DEGREE, mask_hubs: bool = True, seed: int = 42):
    """Build + train the Splink model and return ``(linker, predictions)``.

    Predictions are made at a permissive threshold, so the caller can cluster at
    any higher threshold (e.g. to sweep against a gold set) without re-predicting.
    Pass ``addr_degrees`` (from :func:`address_degrees`) to mask on real full-
    population degrees; otherwise degree is computed within ``df`` (sample-only).
    ``mask_hubs=False`` skips hub-address masking; precision was validated only with
    masking on at the default cutoff of 25.
    """
    d = _mask_aggregators(df, addr_degrees, aggregator_degree, mask_hubs=mask_hubs)
    linker = _train_linker(d, seed)
    preds = linker.inference.predict(threshold_match_probability=0.5)
    return linker, preds


def fit_predict_full(train_df: pd.DataFrame, full_df: pd.DataFrame, *,
                     addr_degrees: pd.DataFrame | None = None,
                     aggregator_degree: int = AGGREGATOR_DEGREE, mask_hubs: bool = True,
                     seed: int = 42, trace: dict | None = None):
    """Train on a dense slice, then predict over the full population.

    On a huge, mostly-unique population Splink's estimated "probability two random
    records match" (λ) collapses toward zero and the model *under-merges even
    identical records* (the low-λ trap). The fix is to learn m/u/λ on a dense
    representative slice (~2-3k records, where λ is well-conditioned) and transfer
    the trained model onto the full set for prediction — term-frequency adjustments
    still recompute over the full population, so name rarity is population-correct.

    Both frames are masked identically. Returns ``(linker_full, predictions)``;
    cluster/​build_portfolios/​feedback_merge consume these exactly as in the eval
    path. ``full_df`` should already be deduped on ``unique_id`` (identities), so a
    record in both the slice and the full set is not double-counted at predict.

    ``trace`` (a dict) receives ``address_masked`` for the full population; see
    :func:`_mask_aggregators`. ``mask_hubs`` and ``aggregator_degree`` apply to both the
    slice and the full population; precision was validated only at masking on, cutoff 25.
    """
    import os
    import tempfile

    from splink import DuckDBAPI, Linker

    dtrain = _mask_aggregators(train_df, addr_degrees, aggregator_degree, mask_hubs=mask_hubs)
    train_linker = _train_linker(dtrain, seed)

    dfull = _mask_aggregators(full_df, addr_degrees, aggregator_degree, trace=trace, mask_hubs=mask_hubs)
    with tempfile.TemporaryDirectory() as td:
        model_path = os.path.join(td, "model.json")
        train_linker.misc.save_model_to_json(model_path)
        # Load the trained m/u/λ onto a linker bound to the full population.
        linker_full = Linker(dfull[COMPARISON_COLS], model_path, db_api=DuckDBAPI())
        preds = linker_full.inference.predict(threshold_match_probability=0.5)
    return linker_full, preds


def cluster(linker, preds, threshold: float = 0.95) -> pd.DataFrame:
    """Cluster predictions into entities at ``threshold`` via Splink's own connected-
    components (ungated); adds ``cluster_id``. Prefer :func:`cluster_gated` — it adds
    the first-name veto below and needs no linker handle."""
    c = linker.clustering.cluster_pairwise_predictions_at_threshold(
        preds, threshold_match_probability=threshold)
    return c.as_pandas_dataframe()


def _addr_key(house, street_norm) -> str:
    """A normalized address token for the common-name veto: digits-only house +
    suffix-normalized street. Folds formatting variants (``140-06`` == ``14006``,
    ``56 BAY 34TH`` == ``56 BAY34``) but keeps genuinely different buildings apart."""
    import re
    h = re.sub(r"\D", "", house) if isinstance(house, str) else ""
    s = street_norm if isinstance(street_norm, str) else ""
    return h + "|" + s


def _pair_trace(above, gamma_col, accepted_index, pre_common, keep, node_rar, akey) -> pd.DataFrame:
    """Per-pair decisions for :func:`cluster_gated`'s trace (see there)."""
    vetoed_common = set()
    if keep is not None:
        vetoed_common = set(pre_common.index[~pd.Series(keep, index=pre_common.index).values])
    accepted = set(accepted_index)
    out = pd.DataFrame({
        "unique_id_l": above["unique_id_l"].to_numpy(), "unique_id_r": above["unique_id_r"].to_numpy(),
        "match_probability": above["match_probability"].to_numpy(),
        "gamma_first_name": above[gamma_col].to_numpy()})
    out["outcome"] = ["accepted" if i in accepted else "rejected" for i in above.index]
    out["reason"] = [None if i in accepted else ("common_name_veto" if i in vetoed_common else "first_name_veto")
                     for i in above.index]
    if node_rar is not None:
        out["name_rarity"] = [node_rar.get(a, 0) for a in out["unique_id_l"]]
        out["same_address"] = [akey.get(a) == akey.get(b) for a, b in zip(out["unique_id_l"], out["unique_id_r"])]
    return out


def cluster_gated(preds, nodes, threshold: float = 0.95, *,
                  gamma_col: str = "gamma_first_name",
                  name_freq: pd.DataFrame | None = None,
                  name_cap: int = 15, trace: dict | None = None) -> pd.DataFrame:
    """Cluster with two precision vetoes, then connected-components.

    **First-name veto** (always on). Splink's pairwise score lets a strong exact-address
    match overpower a first-name disagreement, so two same-surname records at one office
    with *different* first names (JACOB vs JOSEF GUTMAN — different people) merge. Drop
    any edge whose first names genuinely disagree — Splink's own ``gamma_first_name == 0``
    level (both present, Jaro-Winkler below the lowest threshold). Typo/variant/prefix
    pairs sit at gamma ≥ 1 (STEVE/STEVEN, ZACH/ZACHARY, EFSTATHIOS/EFSTAHIOS) and a null
    first name is its own level, so both still merge. Trade-off: genuine nicknames that
    aren't near-matches (ABE/ABRAHAM) won't bridge — acceptable, precision-first.

    **Common-name veto** (on when ``name_freq`` is passed). An exact common full name
    repeated at a *different* address (two unrelated JIN CHENs) merges on name alone —
    the coincidence term-frequency under-penalizes. Drop an edge when the name is common
    (``> name_cap`` distinct identities for its (last_name, first_initial), from
    :func:`name_freq`) AND the two normalized addresses differ (:func:`_addr_key`). Rare
    names stay below the cap, so cross-office merges (Croman ~8) are untouched; same-
    address formatting variants share an address key, so those correct merges survive.
    This mirrors the loop's name-rarity gate, applied to the base linkage.

    ``nodes`` is the record frame (or a unique_id iterable) so every node — including
    singletons Splink would emit — gets a ``cluster_id``.

    ``trace`` (a dict) receives ``pairs``: every pair scored at or above ``threshold`` with its
    ``match_probability``, ``gamma_first_name``, ``outcome`` (accepted or rejected) and ``reason``
    (``first_name_veto`` or ``common_name_veto``), plus ``name_rarity`` and ``same_address`` for
    the common-name test when ``name_freq`` is given. Pairs below the threshold are not recorded.
    Tracing never changes the clusters. Returns the node columns
    (the :data:`COMPARISON_COLS` present) plus ``cluster_id`` — a drop-in for
    :func:`cluster`'s output for scoring / :func:`build_portfolios` / :func:`feedback_merge`.
    """
    p = preds.as_pandas_dataframe() if hasattr(preds, "as_pandas_dataframe") else preds
    if gamma_col not in p.columns:
        raise ValueError(f"{gamma_col!r} not in predictions — fit() sets "
                         "retain_intermediate_calculation_columns=True so it is present")
    node_df = nodes if hasattr(nodes, "columns") else None
    ids = (node_df["unique_id"] if node_df is not None else pd.Series(list(nodes))).tolist()

    above = p[p["match_probability"] >= threshold]
    edges = p[(p["match_probability"] >= threshold) & (p[gamma_col] != 0)]
    pre_common, keep = edges, None
    node_rar = akey = None

    if name_freq is not None:
        if node_df is None:
            raise ValueError("common-name veto needs `nodes` as a record frame")
        rar = {(r.last_name, r.first_initial): r.identities for r in name_freq.itertuples()}
        node_rar = {u: rar.get((ln, fi), 0) for u, ln, fi
                    in zip(node_df["unique_id"], node_df["last_name"], node_df["first_initial"])}
        akey = {u: _addr_key(h, s) for u, h, s
                in zip(node_df["unique_id"], node_df["biz_house"], node_df["biz_street_norm"])}
        # keep an edge unless the name is common AND the addresses genuinely differ
        keep = [(node_rar.get(a, 0) <= name_cap) or (akey.get(a) == akey.get(b))
                for a, b in zip(edges["unique_id_l"], edges["unique_id_r"])]
        edges = edges[pd.Series(keep, index=edges.index).values]

    if trace is not None:
        trace["pairs"] = _pair_trace(above, gamma_col, edges.index, pre_common, keep, node_rar, akey)

    parent = {u: u for u in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for a, b in zip(edges["unique_id_l"], edges["unique_id_r"]):
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    cmap = {u: find(u) for u in ids}
    if node_df is not None:
        out = node_df[[c for c in COMPARISON_COLS if c in node_df.columns]].copy()
    else:
        out = pd.DataFrame({"unique_id": ids})
    out["cluster_id"] = out["unique_id"].map(cmap)
    return out.reset_index(drop=True)


def link(df: pd.DataFrame, *, threshold: float = 0.95, seed: int = 42):
    """Convenience: fit + cluster at one threshold. Returns ``(clusters_df, linker)``."""
    linker, preds = fit(df, seed=seed)
    return cluster(linker, preds, threshold), linker


def build_portfolios(df: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Splink clusters into resolved-entity portfolios — the entity ->
    portfolio stage. At the name+address level the entity *is* the portfolio: its
    building set is the union of its member records' ``bbls`` (this is what recovers
    Croman's / Rashad's WoW-split buildings into one portfolio). One row per entity:
    ``entity_id, name, n_records, n_bbls, bbls``."""
    m = clusters[["unique_id", "cluster_id"]].merge(
        df[["unique_id", "name_full", "bbls", "n_bbls"]], on="unique_id")
    rows = []
    for cid, g in m.groupby("cluster_id"):
        bbls = sorted({b for lst in g["bbls"] for b in (lst or [])})
        name = g.sort_values("n_bbls", ascending=False)["name_full"].iloc[0]
        rows.append({"entity_id": cid, "name": name, "n_records": len(g),
                     "n_bbls": len(bbls), "bbls": bbls})
    return (pd.DataFrame(rows).sort_values("n_bbls", ascending=False)
              .reset_index(drop=True))


def corp_owners_for(conn, bbls=None, with_sources: bool = False) -> pd.DataFrame:
    """Corporate co-owner names on buildings — the cross-office bridge. Returns
    (bbl, corp). E.g. CENTENNIAL PROPERTIES NY spans all of Croman's offices, so his
    740 Broadway and 424 W 51 entities share it. Pass ``bbls`` to scope to a set of
    buildings (an eval slice); pass ``None`` for every building (the full run — far
    cheaper than shipping a 170k-element array as a query parameter).

    Dialect-dispatched like the other reads: the ``bbls=None`` path and DuckDB go through
    ``_read`` (btrim->trim); the Postgres ``bbls`` path keeps the ``= ANY(%(bbls)s)`` param,
    while DuckDB inlines the (internal, numeric) bbl list as an IN clause.

    ``with_sources`` also returns the ``registrationid`` and ``registrationcontactid`` of each
    contact carrying the corporation (across every registration of the BBL, not just the one an
    identity was extracted from)."""
    src = ", r.registrationid AS registrationid, c.registrationcontactid AS registrationcontactid" if with_sources else ""
    base = ("SELECT DISTINCT btrim(r.bbl) AS bbl, upper(btrim(c.corporationname)) AS corp" + src + " "
            "FROM hpd_contacts c JOIN hpd_registrations r ON r.registrationid = c.registrationid "
            "WHERE c.corporationname IS NOT NULL AND length(btrim(c.corporationname)) > 3")
    if bbls is None:
        return _read(conn, base + " AND r.bbl IS NOT NULL")
    if _is_duckdb(conn):
        bbls = list(bbls)
        if not bbls:
            return _read(conn, base + " AND FALSE")
        inlist = ",".join("'" + str(b).replace("'", "''") + "'" for b in bbls)
        return _read(conn, base + f" AND btrim(r.bbl) IN ({inlist})")
    return pd.read_sql(base + " AND btrim(r.bbl) = ANY(%(bbls)s)", conn,
                       params={"bbls": list(bbls)})


# First-name compatibility for the feedback loop, mirroring cluster_gated's first-name veto
# at the entity level. Two same-surname entities that share a corp are still DIFFERENT people
# if their first names genuinely disagree. Compatible when either is missing or the names are
# similar (difflib ratio >= this) — keeps STEVE/STEVEN, ZACH/ZACHARY and typo variants; rejects
# JACOB/JOSEF, ANDREA/FILIPPO.
FIRST_NAME_SIM = 0.7


def _first_name_compatible(a, b) -> bool:
    import difflib
    if not a or not b or a == b:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= FIRST_NAME_SIM


def feedback_merge(df: pd.DataFrame, clusters: pd.DataFrame, corp_df: pd.DataFrame,
                   corp_deg: pd.DataFrame | None = None, corp_cap: int = 25,
                   name_freq: pd.DataFrame | None = None, name_cap: int = 15,
                   trace: dict | None = None) -> pd.DataFrame:
    """One feedback-loop pass: merge pass-1 entities that are name-compatible
    (same last name + first initial) AND share a corporate co-owner across their
    buildings. This bridges the cross-office splits name+address alone can't
    (Croman's 740 Broadway <-> 424 W 51, via Centennial Properties). Three guards:

      * corp_cap — corps shared by more than this many distinct landlords
        (registered agents / big managers) are excluded (aggregator-corp cap). Note that a
        corp with NO row in ``corp_deg`` is excluded too: only corps whose degree is known
        and at most the cap are kept. ``corp_degrees`` counts a corp only where it appears on a
        contact row that also names a person, so corps that appear only as bare corporate-owner
        rows (most of them) never take part in this pass.
      * name_cap — only names with at most this many distinct identities are
        bridged. A shared corp is often just a third-party MANAGER; for a rare name
        (Croman ~8) the pair is still surely one person, but for a common one
        (Smith 25, Chen 232) it isn't — so common names are never corp-bridged.
      * first-name veto — two same-surname entities sharing a corp are still
        different people if their first names genuinely disagree (JACOB vs JOSEF
        GUTMAN). Mirrors cluster_gated's first-name veto at the entity level.

    ``trace`` (a dict) receives, without changing the result (pairs are listed with the smaller
    cluster id first):

      * ``feedback`` — every same-name pair of pass-1 entities that shares a corporation, with
        ``outcome`` (accepted or rejected), ``reason`` (``name_not_rare``, ``first_name_conflict``
        ``degree_cap`` or ``degree_unknown``; null when accepted) and the sorted ``shared_corps``.
        A ``degree_cap`` or ``degree_unknown`` row is a pair that shares only corporations the
        pass removed (found by a second, counterfactual pass over every corporation):
        ``degree_cap`` if at least one of them has a degree above the cap, ``degree_unknown`` if
        none does because they have no degree record.
      * ``feedback_sources`` — the contacts carrying the shared corporations on either entity's
        buildings, when ``corp_df`` has ``registrationid`` and ``registrationcontactid``
        (``corp_owners_for(..., with_sources=True)``). Empty otherwise.

    Returns the clusters frame with a re-mapped ``cluster_id``."""
    from collections import defaultdict

    corp_all = corp_df
    if corp_deg is not None:
        keep = set(corp_deg.loc[corp_deg["degree"] <= corp_cap, "corp"])
        corp_df = corp_df[corp_df["corp"].isin(keep)]
    rare = None
    if name_freq is not None:
        rare = set(map(tuple, name_freq.loc[name_freq["identities"] <= name_cap,
                                            ["last_name", "first_initial"]].to_numpy()))
    m = clusters[["unique_id", "cluster_id", "last_name", "first_initial", "first_name"]].merge(
        df[["unique_id", "bbls"]], on="unique_id")

    def entities(frame):
        corp_by_bbl = frame.groupby("bbl")["corp"].apply(set).to_dict()
        ent = {}
        for cid, g in m.groupby("cluster_id"):
            # `lst if lst is not None` (not `lst or`) — DuckDB returns bbls as numpy arrays,
            # whose truth value is ambiguous; Postgres returns plain lists.
            bbls = {b for lst in g["bbls"] for b in (lst if lst is not None else [])}
            corps = set().union(*(corp_by_bbl.get(b, set()) for b in bbls)) if bbls else set()
            last = g["last_name"].mode()
            init = g["first_initial"].mode()
            first = g["first_name"].mode()
            ent[cid] = {"corps": corps, "bbls": bbls,
                        "last": last.iloc[0] if len(last) else None,
                        "init": init.iloc[0] if len(init) else None,
                        "first": first.iloc[0] if len(first) else None}
        return ent

    def blocks(ent):
        # Block by (last name, first initial); only same-name entities can merge.
        groups = defaultdict(list)
        for cid, e in ent.items():
            if e["last"] and e["corps"]:
                groups[(e["last"], e["init"])].append(cid)
        return groups

    ent = entities(corp_df)
    parent = {cid: cid for cid in ent}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    log = []   # (cluster_l, cluster_r, outcome, reason, shared corps) — trace only
    for key, ids in blocks(ent).items():
        common = rare is not None and key not in rare
        if common and trace is None:
            continue                         # common name — never corp-bridge
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                shared = ent[ids[i]]["corps"] & ent[ids[j]]["corps"]
                if not shared:
                    continue
                if common:
                    log.append((ids[i], ids[j], "rejected", "name_not_rare", shared))
                elif _first_name_compatible(ent[ids[i]]["first"], ent[ids[j]]["first"]):
                    parent[find(ids[i])] = find(ids[j])
                    log.append((ids[i], ids[j], "accepted", None, shared))
                else:
                    log.append((ids[i], ids[j], "rejected", "first_name_conflict", shared))

    if trace is not None:
        if corp_deg is not None:
            degree_of = dict(zip(corp_deg["corp"], corp_deg["degree"]))
            ent_all = entities(corp_all)
            for key, ids in blocks(ent_all).items():
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        a, b = ids[i], ids[j]
                        shared = ent_all[a]["corps"] & ent_all[b]["corps"]
                        if shared and not (ent[a]["corps"] & ent[b]["corps"]):
                            over = any(degree_of.get(c, 0) > corp_cap for c in shared)
                            log.append((a, b, "rejected", "degree_cap" if over else "degree_unknown", shared))
        trace["feedback"] = pd.DataFrame(
            [(min(a, b), max(a, b), o, r, sorted(c)) for a, b, o, r, c in log],
            columns=["base_cluster_l", "base_cluster_r", "outcome", "reason", "shared_corps"])
        trace["feedback_sources"] = _feedback_sources(log, ent, corp_all)

    remap = {cid: find(cid) for cid in ent}
    out = clusters.copy()
    out["cluster_id"] = out["cluster_id"].map(lambda c: remap.get(c, c))
    return out


def _feedback_sources(log, ent, corp_all) -> pd.DataFrame:
    """The contact rows carrying each logged pair's shared corporations on either entity's BBLs."""
    cols = ["base_cluster_l", "base_cluster_r", "corp", "bbl", "registrationid", "registrationcontactid"]
    if not {"registrationid", "registrationcontactid"} <= set(corp_all.columns):
        return pd.DataFrame(columns=cols)
    by_corp = {c: g for c, g in corp_all.groupby("corp")}
    rows = []
    for a, b, _, _, shared in log:
        bbls = ent[a]["bbls"] | ent[b]["bbls"]
        for corp in sorted(shared):
            g = by_corp[corp]
            for r in g[g["bbl"].isin(bbls)].itertuples():
                rows.append((min(a, b), max(a, b), corp, r.bbl, r.registrationid, r.registrationcontactid))
    return pd.DataFrame(rows, columns=cols)
