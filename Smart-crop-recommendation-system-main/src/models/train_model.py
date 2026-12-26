import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data.load_data import FEATURES, MODEL, load_data
from src.utils.preprocessing import build_profiles

def train():
    df = load_data()
    X, y = df[FEATURES], df["label"]
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    scores = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"5-fold accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(X_tr, y_tr)
    print(classification_report(y_te, model.predict(X_te)))
    MODEL.parent.mkdir(exist_ok=True)
    limits = {f: (float(X[f].min()), float(X[f].max())) for f in FEATURES}
    joblib.dump({"model": model, "profiles": build_profiles(df), "limits": limits}, MODEL)
    print(f"Saved {MODEL}")

if __name__ == "__main__":
    train()
