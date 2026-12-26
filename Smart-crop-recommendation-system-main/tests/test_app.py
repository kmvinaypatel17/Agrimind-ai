import numpy as np
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.agents import graph, llm, tools
from src.data.load_data import ROOT
from src.models.train_model import train
from src.rag.store import Store

def fake_embed(texts):
    v = np.array([[t.lower().count(c) + 1 for c in "abcdefghij"] for t in texts], dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def test_agent_approval_and_memory(tmp_path, monkeypatch):
    train()
    store = Store(tmp_path / "t.db", fake_embed, lambda q, ts: range(len(ts)))
    assert store.add(ROOT / "knowledge" / "crops.md") == 22

    def fake_llm(prompt, schema=None):
        if schema is graph.Plan:
            return graph.Plan(search_query="papaya", tools=["weather"], city="Mysuru")
        if schema is graph.Review:
            return graph.Review(grounded=True, feedback="")
        return "Answer [1]"
    monkeypatch.setattr(llm, "generate", fake_llm)
    monkeypatch.setattr(tools, "weather", lambda c: "sunny")
    app = graph.build(store, InMemorySaver())
    cfg = {"configurable": {"thread_id": "1"}}

    assert "__interrupt__" in app.invoke({"question": "papaya?"}, cfg)
    out = app.invoke(Command(resume=True), cfg)
    assert out["evidence"][-1]["text"] == "sunny" and len(out["history"]) == 2

    app.invoke({"question": "and now?"}, cfg)
    out = app.invoke(Command(resume=False), cfg)
    assert all(e["source"] != "weather" for e in out["evidence"]) and len(out["history"]) == 4
