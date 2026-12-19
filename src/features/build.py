"""The one feature module. Training, evaluation and (in Phase 2) the service all call build_features."""

import pandas as pd


def build_features(raw: pd.DataFrame, stats: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Turns raw impressions into model input: one row per input row, in the same order."""
    # raw: the Avazu columns without `click`. In serving the values come from JSON, so any of them may be missing,
    # null or of the wrong type; such a field gets a default, never an error, and the output has no NaN.
    # stats: the stats table of the day the rows are scored on (read_stats_day of src/common/io.py).
    # params: the model's feature parameters, saved with it as feature_params.json. They hold at least
    # "publisher_col" (site_id or app_id) and "alpha" (the smoothing pseudo-count). You may add keys, but give each
    # a default when it is missing: the public tests pass only these two.
    publisher_col = params["publisher_col"]
    alpha = float(params["alpha"])

    # 1. Extract global prior CTR from stats (fallback safely if missing)
    global_rows = stats[stats["key_type"] == "global"]
    if len(global_rows) > 0:
        global_imps = float(global_rows["imps"].sum())
        global_clicks = float(global_rows["clicks"].sum())
        prior = global_clicks / global_imps if global_imps > 0 else 0.0
    else:
        prior = 0.0

    # Helper to safely extract a key column as strings, handling missing/null/wrong types
    def get_key_series(col_name: str) -> pd.Series:
        if col_name not in raw.columns:
            return pd.Series([""] * len(raw), index=raw.index, dtype="object")
        return raw[col_name].fillna("").astype(str)

    # Helper to merge stats for a given key_type and compute smoothed CTR + imps
    def lookup_stats(key_type: str, keys: pd.Series) -> tuple[pd.Series, pd.Series]:
        sub = stats[stats["key_type"] == key_type][["key", "imps", "clicks"]].copy()
        sub["key"] = sub["key"].astype(str)

        temp = pd.DataFrame({"key": keys.values}, index=raw.index)
        merged = temp.merge(sub, on="key", how="left")

        imps = merged["imps"].fillna(0).astype("int64")
        clicks = merged["clicks"].fillna(0).astype("int64")

        ctr = (clicks + alpha * prior) / (imps + alpha) if alpha > 0 else pd.Series(
            [prior] * len(raw), index=raw.index, dtype="float64"
        )
        imps.index = raw.index
        ctr.index = raw.index
        return imps, ctr

    # 2. Compute publisher and device_model stats
    pub_imps, pub_ctr = lookup_stats("publisher", get_key_series(publisher_col))
    dev_imps, dev_ctr = lookup_stats("device_model", get_key_series("device_model"))

    # 3. Return a clean DataFrame aligned with raw.index, with no NaNs
    return pd.DataFrame(
        {
            "global_ctr": prior,
            "publisher_imps": pub_imps,
            "publisher_ctr": pub_ctr,
            "device_model_imps": dev_imps,
            "device_model_ctr": dev_ctr,
        },
        index=raw.index,
    )
