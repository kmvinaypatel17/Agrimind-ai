import os, uuid
import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.title("🌱 AgriAgent")
ss = st.session_state
ss.setdefault("thread", str(uuid.uuid4()))
ss.setdefault("log", [])
ss.setdefault("pending", None)

def call(path, **kw):
    r = httpx.post(API + path, timeout=1800, **kw)
    if r.is_error:
        st.error(r.text)
        st.stop()
    return r.json()

def handle(res):
    if res["status"] == "needs_approval":
        ss.pending = res["request"]
    else:
        ss.pending = None
        ss.log.append(("assistant", res["answer"], res))
    st.rerun()

with st.sidebar:
    f = st.file_uploader("Add a document", type=["pdf", "docx", "txt", "md"])
    if f and st.button("Index it"):
        st.success(call("/documents", files={"file": (f.name, f.getvalue())}))
    soil = None
    if st.checkbox("Use my soil values"):
        defaults = dict(N=90, P=42, K=43, temperature=21, humidity=82, ph=6.5, rainfall=203)
        soil = {k: st.number_input(k, value=float(v)) for k, v in defaults.items()}

for role, text, res in ss.log:
    with st.chat_message(role):
        st.markdown(text)
        if res:
            if not res["grounded"]:
                st.warning("The reviewer could not verify this answer.")
            with st.expander("Sources"):
                for i, s in enumerate(res["sources"], 1):
                    st.write(f"[{i}] {s['source']}" + (f", page {s['page']}" if s["page"] else ""))
                    st.caption(s["text"])

if ss.pending:
    st.info(f"Allow external tools? {ss.pending}")
    yes, no = st.columns(2)
    for col, label, ok in ((yes, "Approve", True), (no, "Deny", False)):
        if col.button(label):
            handle(call("/approve", json={"thread_id": ss.thread, "approved": ok}))
elif q := st.chat_input("Ask about crops"):
    ss.log.append(("user", q, None))
    handle(call("/chat", json={"thread_id": ss.thread, "question": q, "soil": soil}))
