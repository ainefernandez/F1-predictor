"""Score a predicted qualifying order against the official one."""
import pandas as pd


def score_sessions(df, pred):
    """One row per session. Lower values in `pred` mean quicker."""
    rows = []
    for key, g in df.dropna(subset=["position"]).groupby("session_key"):
        # a driver we know nothing about goes last
        rank = g[pred].rank(method="first", na_option="bottom")
        real = g["position"]
        rows.append({
            "session_key": key,
            "year": g["year"].iloc[0],
            "is_sprint": g["is_sprint"].iloc[0],
            "order": rank.corr(real, method="spearman"),
            "pole": float(real[rank == 1].iloc[0] == 1),
            "top3": ((rank <= 3) & (real <= 3)).sum(),
            "q3": ((rank <= 10) & (real <= 10)).sum(),
        })
    return pd.DataFrame(rows)
