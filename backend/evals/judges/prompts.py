"""E7 judge prompts. "base" = openevals defaults; "rubric" = the labelling guide made explicit.

The base prompts also penalise style ("precise terminology", "incomplete"), which the human labels
don't. The rubric prompts state the same pass/fail lines the labeller uses, so disagreements
come from judgement, not from different definitions. Few-shot examples are appended at run time
from labelled dev rows (calibration.few_shot).
"""

from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

RUBRIC_CORRECTNESS = """You grade whether an answer to a question about research papers, code \
or videos is correct, by comparing it with a reference answer written by an expert.

PASS (true) when:
- the answer states the key facts of the reference (numbers, names, the yes/no verdict), and
- nothing in the answer contradicts the reference.

Do NOT fail an answer for:
- extra correct detail beyond the reference, or a different but equivalent wording
- formatting, length, tone, or a short hedge
- minor rounding that keeps the meaning (e.g. 28.4 vs 28.40)

FAIL (false) when:
- a key fact of the reference is missing or wrong (wrong number, wrong entity, wrong direction)
- the answer contradicts the reference anywhere, even in a side claim
- the answer covers only part of a multi-part question

<question>
{inputs}
</question>

<reference_answer>
{reference_outputs}
</reference_answer>

<answer>
{outputs}
</answer>

Grade only against the reference; do not use your own knowledge of the topic."""

RUBRIC_GROUNDEDNESS = """You grade whether every claim in an answer is supported by the \
retrieved context it was written from.

PASS (true) when each factual claim in the answer can be found in the context, either stated \
directly or as a plain paraphrase or direct consequence of it.

Do NOT fail an answer for:
- text-extraction noise in the context (broken hyphenation, ligatures like "ﬁ", odd spacing)
- restating the question, connective phrases, or saying which source a claim comes from
- trivially true statements (arithmetic, definitions of common words)

FAIL (false) when any single claim:
- is absent from the context (outside knowledge counts as unsupported, even if true)
- changes a number, unit, name, or the direction of a comparison found in the context
- merges facts from different passages into a statement none of them makes

<context>
{context}
</context>

<answer>
{outputs}
</answer>

Check each claim in turn. One unsupported claim is enough to fail."""

PROMPTS = {
    "base": {"correctness": CORRECTNESS_PROMPT, "groundedness": RAG_GROUNDEDNESS_PROMPT},
    "rubric": {"correctness": RUBRIC_CORRECTNESS, "groundedness": RUBRIC_GROUNDEDNESS},
}
