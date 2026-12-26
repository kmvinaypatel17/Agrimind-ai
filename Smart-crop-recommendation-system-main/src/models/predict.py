from functools import lru_cache
import joblib
import pandas as pd

from src.data.load_data import FEATURES, MODEL
from src.utils.preprocessing import explain, range_warnings

@lru_cache
def load_bundle():
    if not MODEL.exists():
        raise FileNotFoundError("Model missing. Run: python -m src.models.train_model")
    return joblib.load(MODEL)

def recommend(values, top_k=3):
    b = load_bundle()
    probs = b["model"].predict_proba(pd.DataFrame([values])[FEATURES])[0]
    ranked = sorted(zip(b["model"].classes_, probs), key=lambda p: -p[1])[:top_k]
    return {
        "recommendations": [{"crop": str(c), "score": round(float(p), 3),
                             "explanation": explain(values, b["profiles"][c])}
                            for c, p in ranked if p > 0],
        "warnings": range_warnings(values, b["limits"]),
    }
