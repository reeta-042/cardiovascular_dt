
#build_snapshot_features(): one row per patient, single time point
    #(Framingham/Cleveland style datasets)
    
#build_longitudinal_features(): one row per patient, aggregating
    #across multiple visits (works with MIMIC / your own OCR'd records
    #once you have repeated visits per patient)



#expected, must-have values: patient_id, visit_date, sbp, dbp, heart_rate, total_chol, hdl, ldl,
# glucose, creatinine, bmi, smoker, diabetes, age, sex

import pandas as pd
import numpy as np

from ehr.clinical_scores import bp_category


def build_snapshot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Single-visit feature engineering (adds derived, non-ML columns)."""
    out = df.copy()
    out["pulse_pressure"] = out["sbp"] - out["dbp"]
    out["map"] = out["dbp"] + (out["sbp"] - out["dbp"]) / 3
    out["bp_category"] = out.apply(
        lambda r: bp_category(r["sbp"], r["dbp"]), axis=1
    )
    # one-hot encode the rule-based category so it's usable as an ML feature
    out = pd.get_dummies(out, columns=["bp_category"], prefix="bpcat")
    return out


def build_longitudinal_features(df_long: pd.DataFrame) -> pd.DataFrame:
   
    #Aggregates repeated visits per patient into a single feature row
  
    df_long = df_long.sort_values(["patient_id", "visit_date"])

    agg_funcs = {
        "sbp": ["mean", "std", "min", "max"],
        "dbp": ["mean", "std", "min", "max"],
        "heart_rate": ["mean", "std"],
        "total_chol": ["mean", "last"],
        "hdl": ["mean", "last"],
        "ldl": ["mean", "last"],
        "glucose": ["mean", "last"],
        "creatinine": ["mean", "last"],
        "bmi": ["mean", "last"],
    }

    grouped = df_long.groupby("patient_id").agg(agg_funcs)
    grouped.columns = ["_".join(c) for c in grouped.columns]
    grouped = grouped.reset_index()

    # trend slope: simple linear regression slope of SBP over visit index
    def sbp_slope(g):
        if len(g) < 2:
            return 0.0
        x = np.arange(len(g))
        y = g["sbp"].values
        slope = np.polyfit(x, y, 1)[0]
        return slope

    slopes = (
        df_long.groupby("patient_id")
        .apply(sbp_slope)
        .rename("sbp_trend_slope")
        .reset_index()
    )
    grouped = grouped.merge(slopes, on="patient_id", how="left")

    # visit count and recency-weighted last SBP category
    visit_counts = df_long.groupby("patient_id").size().rename("num_visits")
    grouped = grouped.merge(visit_counts, on="patient_id", how="left")

    # static, non-repeating fields (age, sex, smoker, diabetes) -> take last
    static_cols = [c for c in ["age", "sex", "smoker", "diabetes"]
                   if c in df_long.columns]
    if static_cols:
        statics = df_long.groupby("patient_id")[static_cols].last().reset_index()
        grouped = grouped.merge(statics, on="patient_id", how="left")

    return grouped


if __name__ == "__main__":
    pass
    # demo = pd.DataFrame({
    #     "patient_id": [1, 1, 1, 2, 2],
    #     "visit_date": pd.to_datetime(
    #         ["2024-01-01", "2024-04-01", "2024-08-01", "2024-02-01", "2024-06-01"]
    #     ),
    #     "sbp": [128, 135, 142, 118, 120],
    #     "dbp": [82, 85, 90, 76, 78],
    #     "heart_rate": [72, 75, 78, 68, 70],
    #     "total_chol": [190, 195, 200, 170, 172],
    #     "hdl": [45, 44, 43, 55, 54],
    #     "ldl": [120, 125, 130, 90, 92],
    #     "glucose": [95, 98, 102, 85, 86],
    #     "creatinine": [0.9, 0.9, 1.0, 0.8, 0.8],
    #     "bmi": [27.5, 27.8, 28.0, 22.1, 22.3],
    #     "age": [55, 55, 55, 40, 40],
    #     "sex": ["M", "M", "M", "F", "F"],
    #     "smoker": [1, 1, 1, 0, 0],
    #     "diabetes": [0, 0, 0, 0, 0],
    # })
    # print(build_longitudinal_features(demo))
