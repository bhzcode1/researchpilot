import statistics as st
from unittest.mock import patch
from app.ingest.pipeline import ingest
from app.rag import retrievers as R
from app.rag.grading import _words
from evals.evaluators.retrieval import evidence_metrics
from tests.evals.test_rag_evals import CI_SOURCES, CI_USER, gate_rows
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as SW
for s in CI_SOURCES: ingest(s, CI_USER)
rows = gate_rows(); chunks = R.load_user_chunks(CI_USER)
V = R.get_retriever(CI_USER, k=400); B = R.get_bm25_retriever(CI_USER, k=400)
tok = R.tokenize
with patch.object(R, "tokenize", lambda t: [w for w in tok(t) if w not in SW]): BS = R.get_bm25_retriever(CI_USER, k=400)
def rank(docs, ev):
    for i, d in enumerate(docs, 1):
        m = evidence_metrics([d.page_content], [ev], k=1)
        if m["hit"]: return i
for x in rows:
    if x["id"] in ("g007", "g014", "g020", "g025", "g033", "g054", "g056"):
        v, b, bs = (r.invoke(x["question"]) for r in (V, B, BS))
        print("MISS", x["id"], "|", x["question"])
        for e in x["gold_evidence"]: print("   MISS-EV", repr(e[:110]), "vector", rank(v, e), "bm25", rank(b, e), "bm25-nostop", rank(bs, e), "of", len(chunks))
cv = {x["id"]: V.invoke(x["question"]) for x in rows}
for bn, br in (("bm25", B), ("nostop", BS)):
    cb = {x["id"]: br.invoke(x["question"]) for x in rows}
    for fk in (20, 50):
        for k in (5, 8):
            ms = [evidence_metrics([d.page_content for d in R.rrf([cv[x["id"]][:fk], cb[x["id"]][:fk]], k)], x["gold_evidence"], k=k) for x in rows]
            print(f"RESULT {bn:<7} fetch={fk} k={k} hit={st.fmean(m['hit'] for m in ms):.3f} recall={st.fmean(m['recall'] for m in ms):.3f} mrr={st.fmean(m['mrr'] for m in ms):.3f} miss={[x['id'] for x, m in zip(rows, ms) if not m['hit']]}")
