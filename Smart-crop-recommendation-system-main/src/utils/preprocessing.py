from src.data.load_data import FEATURES

def build_profiles(df):
    """Typical (5th-95th percentile) range of every feature for every crop."""
    g = df.groupby("label")[FEATURES]
    lo, hi = g.quantile(0.05), g.quantile(0.95)
    return {c: {f: (float(lo.loc[c, f]), float(hi.loc[c, f])) for f in FEATURES} for c in lo.index}

def range_warnings(values, limits):
    return [f"{f}={values[f]} is outside the training data ({lo:.1f} to {hi:.1f})"
            for f, (lo, hi) in limits.items() if not lo <= values[f] <= hi]

def explain(values, profile):
    return [{"feature": f, "value": values[f], "typical": [round(lo, 1), round(hi, 1)],
             "status": "low" if values[f] < lo else "high" if values[f] > hi else "typical"}
            for f, (lo, hi) in profile.items()]
