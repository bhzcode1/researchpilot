import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import app.rag.retrievers as retrievers
from app.core.schemas import Report
from app.rag.chain import build_rag_chain, format_docs
from app.rag.retrievers import RETRIEVERS, get_bm25_retriever, rerank

DOCS = [
    Document(
        page_content="Multi-head attention runs several attention heads in parallel.",
        metadata={"chunk_id": "d1_c14", "source": "paper.pdf", "page": 5},
    )
]
REPORT = Report(title="t", summary="s", findings=[], answerable=True, confidence=0.9)


class FakeLLM:
    """Captures the prompt and returns a fixed Report (no network)."""

    def __init__(self):
        self.prompts = []

    def with_structured_output(self, schema):
        assert schema is Report
        return RunnableLambda(lambda p: self.prompts.append(p.to_string()) or REPORT)


def test_chain_returns_docs_and_report_and_shows_chunk_ids_to_model():
    llm = FakeLLM()
    chain = build_rag_chain("u1", retriever=RunnableLambda(lambda q: DOCS), llm=llm, grade=False)
    out = chain.invoke("What is multi-head attention?")
    assert out["report"] == REPORT and out["docs"] == DOCS
    prompt = llm.prompts[0]
    assert 'chunk_id="d1_c14"' in prompt and 'page="5"' in prompt
    assert "Question: What is multi-head attention?" in prompt


def test_citation_source_and_page_come_from_retrieved_chunk():
    cited = Report.model_validate(
        {
            "title": "t",
            "summary": "s",
            "answerable": True,
            "confidence": 0.9,
            "findings": [
                {
                    "claim": "c",
                    "citations": [
                        {"source": "?", "chunk_id": "d1_c14", "quote": "heads in parallel"},
                        {"source": "made-up", "chunk_id": "not_retrieved", "quote": "q"},
                    ],
                }
            ],
        }
    )
    llm = FakeLLM()
    llm.with_structured_output = lambda schema: RunnableLambda(lambda p: cited)
    chain = build_rag_chain("u1", retriever=RunnableLambda(lambda q: DOCS), llm=llm, grade=False)
    (good,) = chain.invoke("q")["report"].findings[0].citations  # unretrieved chunk is dropped
    assert (good.source, good.page) == ("paper.pdf", 5)


def test_format_docs_marks_empty_context():
    assert format_docs([]) == "(no sources found)"


@pytest.mark.parametrize("name", sorted(RETRIEVERS))
def test_every_retriever_requires_user_id(name):
    with pytest.raises(ValueError):
        RETRIEVERS[name]("")


def test_bm25_ranks_exact_term_match_first_and_respects_k():
    docs = [
        Document(page_content=t, metadata={"chunk_id": f"c{i}"})
        for i, t in enumerate(
            [
                "LoRA freezes the pretrained weights.",
                "BERT uses BooksCorpus and Wikipedia.",
                "Attention heads run in parallel.",
                "Dropout is applied to residuals.",
            ]
        )
    ]
    got = get_bm25_retriever("u1", k=2, docs=docs).invoke("Which corpora? booksCorpus, wikipedia")
    assert [d.metadata["chunk_id"] for d in got][:1] == ["c1"] and len(got) == 2


def test_bm25_empty_corpus_returns_nothing():
    assert get_bm25_retriever("u1", docs=[]).invoke("anything") == []


def test_rerank_orders_by_cross_encoder_score_and_keeps_k(monkeypatch):
    class FakeCE:
        def predict(self, pairs):
            return [len(text) for _, text in pairs]  # longer chunk = more relevant

    monkeypatch.setattr(retrievers, "_cross_encoder", lambda model: FakeCE())
    docs = [Document(page_content="x" * n, metadata={"chunk_id": f"c{n}"}) for n in (1, 3, 2)]
    got = rerank("q", docs, k=2, model="any")
    assert [d.metadata["chunk_id"] for d in got] == ["c3", "c2"]
    assert rerank("q", [], k=2, model="any") == []


def _docs(*ids):
    return [Document(page_content=i, metadata={"chunk_id": i}) for i in ids]


def test_rrf_rewards_docs_ranked_high_in_several_lists():
    fused = retrievers.rrf([_docs("a", "b", "c"), _docs("b", "d"), _docs("b", "a")], k=2)
    assert [d.metadata["chunk_id"] for d in fused] == ["b", "a"]


def test_multi_query_searches_original_plus_rephrasings(monkeypatch):
    seen = []
    fake_hybrid = RunnableLambda(lambda q: seen.append(q) or _docs(q))
    monkeypatch.setattr(retrievers, "get_hybrid_retriever", lambda *a, **kw: fake_hybrid)

    class FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _p: schema(queries=["r1", "r2", "r3", "r4"]))

    got = retrievers.get_multi_query_retriever("u1", k=10, n=3, llm=FakeLLM()).invoke("q")
    assert sorted(seen) == ["q", "r1", "r2", "r3"]  # extra rephrasings are dropped
    assert {d.metadata["chunk_id"] for d in got} == {"q", "r1", "r2", "r3"}


def test_rrf_counts_a_chunk_id_once_per_list():
    # once per list: B (ranks 2, 1) beats A (ranks 1, 3). Summing A's repeats would flip it.
    fused = retrievers.rrf([_docs("A", "B", "A", "A", "A"), _docs("B", "C", "A")], k=2)
    assert [d.metadata["chunk_id"] for d in fused] == ["B", "A"]


def test_multi_query_falls_back_to_original_question_when_llm_fails(monkeypatch):
    seen = []
    fake_hybrid = RunnableLambda(lambda q: seen.append(q) or _docs(q))
    monkeypatch.setattr(retrievers, "get_hybrid_retriever", lambda *a, **kw: fake_hybrid)

    def boom(_p):
        raise RuntimeError("429 rate limit")

    class FailingLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(boom)

    got = retrievers.get_multi_query_retriever("u1", llm=FailingLLM()).invoke("q")
    assert seen == ["q"] and [d.metadata["chunk_id"] for d in got] == ["q"]


def _cited_report(*quotes_by_chunk):
    findings = [
        {"claim": f"c{i}", "citations": [{"source": "s", "chunk_id": cid, "quote": q}]}
        for i, (cid, q) in enumerate(quotes_by_chunk)
    ]
    return Report.model_validate(
        {"title": "t", "summary": "s", "answerable": True, "confidence": 0.9, "findings": findings}
    )


class FakeGrader:
    def __init__(self, keep=None, error=False):
        self.keep, self.error, self.calls = keep, error, 0

    def with_structured_output(self, schema):
        def grade(_prompt):
            self.calls += 1
            if self.error:
                raise RuntimeError("429")
            return schema(chunk_ids=self.keep)

        return RunnableLambda(grade)


TWO = [
    *DOCS,
    Document(
        page_content="Dropout is 0.1.", metadata={"chunk_id": "d1_c20", "source": "p", "page": 7}
    ),
]
TWO_DOCS = RunnableLambda(lambda q: TWO)


def test_grading_drops_irrelevant_chunks_before_answering():
    llm = FakeLLM()
    out = build_rag_chain("u1", TWO_DOCS, llm, FakeGrader(["d1_c14"]), grade=True).invoke("q")
    assert out["retrieved"] == TWO and out["docs"] == DOCS
    assert "d1_c20" not in llm.prompts[0]


def test_no_relevant_chunk_abstains_without_calling_answer_model():
    llm = FakeLLM()
    out = build_rag_chain("u1", TWO_DOCS, llm, FakeGrader([]), grade=True).invoke("q")
    assert out["report"].answerable is False and out["docs"] == [] and llm.prompts == []


def test_grader_failure_keeps_all_chunks():
    llm = FakeLLM()
    out = build_rag_chain("u1", TWO_DOCS, llm, FakeGrader(error=True), grade=True).invoke("q")
    assert out["docs"] == TWO and len(llm.prompts) == 1


def test_invented_quote_is_dropped_and_lone_finding_becomes_abstention():
    from app.rag.grading import drop_unsupported

    mixed = _cited_report(("d1_c14", "runs several attention heads"), ("d1_c14", "uses 96 heads"))
    kept = drop_unsupported(mixed, DOCS)
    assert [f.claim for f in kept.findings] == ["c0"] and kept.answerable
    invented = drop_unsupported(_cited_report(("d1_c14", "trained on 1T tokens of code")), DOCS)
    assert invented.findings == [] and invented.answerable is False


def test_quote_support_tolerates_pdf_formatting_but_not_paraphrase():
    from app.rag.grading import quote_support

    chunk = "Each pre- training took 4 days to com-\nplete on 16 Cloud TPUs (64 TPU chips total)."
    assert quote_support("Each pre-training took 4 days to complete", chunk) == 1.0
    assert quote_support("took 4 days ... 16 Cloud TPUs", chunk) >= 0.5
    assert quote_support("Training lasted about a week on GPUs", chunk) < 0.5


def test_tokenize_splits_snake_case_so_words_match():
    assert retrievers.tokenize("We used warmup_steps = 4000") == [
        "we",
        "used",
        "warmup",
        "steps",
        "4000",
    ]


HINDI = "ध्यान तंत्र मॉडल को लंबे वाक्यों में दूर के शब्दों को जोड़ने में मदद करता है।"
TAMIL = "கவன அமைப்பு மாதிரிக்கு நீண்ட வாக்கியங்களில் தொலைவில் உள்ள சொற்களை இணைக்க உதவுகிறது."


@pytest.mark.parametrize("chunk", [HINDI, TAMIL], ids=["hindi", "tamil"])
def test_quote_support_accepts_exact_indic_quotes(chunk):
    from app.rag.grading import quote_support

    assert quote_support(chunk, f"1. {chunk} (2024)") == 1.0


def test_quote_support_rejects_invented_hindi_quote():
    from app.rag.grading import quote_support

    assert quote_support("मॉडल को दस लाख पुस्तकों पर एक सप्ताह तक प्रशिक्षित किया गया", HINDI) < 0.5


def test_quote_support_sees_a_changed_vowel_sign():
    from app.rag.grading import quote_support

    # की/का differ only in a combining mark; dropping marks would call these the same quote
    assert quote_support("मॉडल की गति", "मॉडल का गति") < 0.5


def test_quote_support_judges_the_hindi_words_not_just_the_english_terms_in_them():
    from app.rag.grading import quote_support

    chunk = "BERT Large मॉडल को चार दिन तक प्रशिक्षित किया गया।"
    assert quote_support("BERT Large ने सभी मानव विशेषज्ञों को हरा दिया", chunk) < 0.5


@pytest.mark.parametrize(
    "text, words",
    [("हिन्दी की किताब", ["हिन्दी", "की", "किताब"]), ("தமிழ் மொழி", ["தமிழ்", "மொழி"])],
    ids=["hindi", "tamil"],
)
def test_tokenize_keeps_vowel_signs_inside_words(text, words):
    assert retrievers.tokenize(text) == words


def test_tokenize_leaves_english_tokens_unchanged():
    # an emoji's invisible variation selector is a combining mark, but not a word
    text = "⚠️ Don't use BERT_LARGE: naïve F1=0.9, state-of-the-art!"
    assert retrievers.tokenize(text) == (
        ["don", "t", "use", "bert", "large", "naïve", "f1", "0", "9", "state", "of", "the", "art"]
    )
