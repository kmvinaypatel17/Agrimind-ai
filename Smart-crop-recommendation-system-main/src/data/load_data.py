from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Crop_recommendation.csv"
MODEL = ROOT / "models" / "crop_model.pkl"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

def load_data():
    return pd.read_csv(DATA)
