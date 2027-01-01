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
            # all of them right, in any order or in the exact order
            "top3_any": ((rank <= 3) == (real <= 3)).all(),
            "top3_exact": (rank[real <= 3] == real[real <= 3]).all(),
            "top10_any": ((rank <= 10) == (real <= 10)).all(),
            "top10_exact": (rank[real <= 10] == real[real <= 10]).all(),
            # how many of the real top 10 were predicted in their exact place
            "places": (rank[real <= 10] == real[real <= 10]).sum(),
        })
    return pd.DataFrame(rows)
