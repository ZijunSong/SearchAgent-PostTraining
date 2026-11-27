"""Prompt templates (spec §5.2).

Two fixed call templates: query call outputs `<query>...</query>`; final call
outputs `<answer>...</answer>`. Free-form reasoning before the tag is allowed.

v1.1 (2026-11-05, after the r14 A0 baseline): both S2 call prompts now carry a
one-shot format example and an explicit "tag last" instruction. r14 showed 44.8%
model_invalid_answer — no-think S2 wrote long reasoning without ever emitting
the `<answer>...</answer>` wrapper. The example is part of the FROZEN protocol:
any change here must bump protocol_revision and re-run ALL five arms.

NOTE: the literal closing markers are built by string concatenation at import
time. Do NOT inline the full closing tag literal into tool-protocol-sensitive
contexts (learned from the search_agent_latency project: a closing tag written
literally inside an LLM-tool parameter can truncate the call itself).
"""

QUERY_OPEN = "<query>"
QUERY_CLOSE = "<" + "/query>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "<" + "/answer>"

S2_SYSTEM_PROMPT = (
    "You are a search agent that answers multi-hop questions by issuing search "
    "queries and reading retrieved evidence. "
    "When asked to propose a search query, respond with a single search query "
    "wrapped in " + QUERY_OPEN + "... " + QUERY_CLOSE + ". "
    "When asked for the final answer, respond with a short answer wrapped in "
    + ANSWER_OPEN + "... " + ANSWER_CLOSE + ". "
    "Always put the tag-wrapped content at the very END of your response."
)

RETRIEVAL_RESULT_TEMPLATE = "[{rank}] title: {title}\ntext: {text}"

EVIDENCE_HEADER = "Retrieved evidence so far:"

QUERY_CALL_PROMPT = """Question: {question}

{evidence_block}

You have {remaining_searches} search call(s) left. Propose the next search query.
Output ONLY the query wrapped in {open}...{close}, like:
{open}Eiffel Tower completion year{close}
Your response must END with {close}."""

FINAL_CALL_PROMPT = """Question: {question}

{evidence_block}

Based on the evidence above, answer the question.
Output the answer wrapped in {open}...{close}, like:
{open}March 1889{close}
Keep the answer short (a name, date, or phrase). Your response must END with {close}."""

NO_EVIDENCE_NOTE = "(No evidence kept so far.)"

SUFFICIENCY_S1_SYSTEM = (
    "You are a lightweight controller that decides whether the collected evidence "
    "is sufficient to answer the question. Output exactly one label."
)
