"""Retrieval accuracy (hit@3, MRR) for each search mode. Run: python -m eval.evaluate"""
from src.data.load_data import ROOT
from src.rag.store import Store

CASES = [("Which crop needs winter chilling?", "apple"), ("Fruit that splits with irregular watering", "pomegranate"),
         ("Fibre crop that needs water for retting", "jute"), ("Which pest is fall armyworm a threat to?", "maize"),
         ("Pulse suited to hot sandy soil", "mothbeans"), ("Plantation crop grown in shade on hills", "coffee"),
         ("Vine where humidity raises mildew risk", "grapes"), ("Crop that likes standing water", "rice"),
         ("Palm for coastal areas", "coconut"), ("Which fruit gets ringspot virus?", "papaya")]

store = Store(ROOT / "storage" / "eval.db")
store.add(ROOT / "knowledge" / "crops.md")
for mode in ("vector", "bm25", "hybrid", "rerank"):
    hit = mrr = 0
    for question, crop in CASES:
        found = [d["text"].startswith(f"## {crop}") for d in store.search(question, 3, mode)]
        if True in found:
            hit += 1
            mrr += 1 / (found.index(True) + 1)
    print(f"{mode:7} hit@3={hit / len(CASES):.2f} MRR={mrr / len(CASES):.2f}")
