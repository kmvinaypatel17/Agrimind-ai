import sqlite3
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from src.agents.graph import build
from src.data.load_data import ROOT
from src.models.predict import recommend
from src.rag.store import Store

app = FastAPI(title="AgriAgent")

class Soil(BaseModel):
    N: float = Field(ge=0, le=300)
    P: float = Field(ge=0, le=300)
    K: float = Field(ge=0, le=300)
    temperature: float = Field(ge=-10, le=60)
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0, le=5000)

class Chat(BaseModel):
    thread_id: str
    question: str = Field(min_length=1, max_length=1000)
    soil: Soil | None = None

class Approval(BaseModel):
    thread_id: str
    approved: bool

@lru_cache
def store():
    s = Store()
    if not s.docs:
        s.add(ROOT / "knowledge" / "crops.md")
    return s

@lru_cache
def graph():
    s = store()
    return build(s, SqliteSaver(sqlite3.connect(ROOT / "storage" / "memory.db", check_same_thread=False)))

def run(payload, thread_id):
    try:
        out = graph().invoke(payload, {"configurable": {"thread_id": thread_id}})
    except Exception as e:
        raise HTTPException(502, f"Agent failed: {type(e).__name__}: {e}")
    if "__interrupt__" in out:
        return {"status": "needs_approval", "request": out["__interrupt__"][0].value}
    return {"status": "done", "answer": out["answer"], "grounded": out["grounded"], "sources": out["evidence"]}

@app.post("/documents")
def upload(file: UploadFile):
    name = Path(file.filename).name
    if Path(name).suffix.lower() not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(415, "Use PDF, DOCX, TXT or MD")
    folder = ROOT / "storage" / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(file.file.read())
    return {"file": name, "chunks": store().add(folder / name)}

@app.post("/predict")
def predict(soil: Soil):
    return recommend(soil.model_dump())

@app.post("/chat")
def chat(c: Chat):
    return run({"question": c.question, "soil": c.soil.model_dump() if c.soil else None}, c.thread_id)

@app.post("/approve")
def approve(a: Approval):
    return run(Command(resume=a.approved), a.thread_id)
