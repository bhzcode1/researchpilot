import os, statistics as st
from unittest.mock import patch
from app.core.config import get_settings
from app.ingest import embed
from app.ingest.pipeline import ingest
from app.rag import retrievers as R
from evals.evaluators.retrieval import evidence_metrics
from tests.evals.test_rag_evals import CI_SOURCES, CI_USER, gate_rows
from langchain_huggingface import HuggingFaceEmbeddings

for s in CI_SOURCES: ingest(s, CI_USER)
rows = gate_rows()
base = embed.get_embeddings()
P = "Represent this sentence for searching relevant passages: "
class Prefixed:
    def __init__(s, m): s.m = m
    def embed_query(s, q): return s.m.embed_query(P + q)
    def embed_documents(s, d): return s.m.embed_documents(d)
from langchain_core.embeddings import Embeddings
class PE(Prefixed, Embeddings): pass
print("questions", len(rows))
for name, emb in (("plain", base), ("instruction", PE(base))):
    with patch.object(R, "get_embeddings", lambda e=emb: e):
        for k in (5, 8, 10, 12):
            r = R.get_hybrid_retriever(CI_USER, k=k, fetch_k=20)
            ms, chars = [], []
            for x in rows:
                t = [d.page_content for d in r.invoke(x["question"])]
                chars.append(sum(map(len, t))); ms.append(evidence_metrics(t, x["gold_evidence"], k=k))
            miss = [x["id"] for x, m in zip(rows, ms) if not m["hit"]]
            part = [x["id"] for x, m in zip(rows, ms) if m["hit"] and m["recall"] < 1]
            print(f"RESULT {name:<12} k={k:<3} hit={st.fmean(m['hit'] for m in ms):.3f} recall={st.fmean(m['recall'] for m in ms):.3f} mrr={st.fmean(m['mrr'] for m in ms):.3f} chars={st.fmean(chars):.0f} miss={miss} partial={part}")
