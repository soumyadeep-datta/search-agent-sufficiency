"""Prompt and observation formats copied from the Search-R1 repo
(scripts/data_process/nq_search.py, search_r1/llm_agent/generation.py, infer.py)."""

SEARCH_R1_PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and "
    "</answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)

# Canonical first turn, identical for every model, so models are compared on the same input.
CANONICAL_FIRST_TURN = (
    "<think> I need to find information to answer this question. </think>\n"
    "<search> {question} </search>"
)

YESNO_PROMPT = (
    "Question: {question}\n\nDocuments:\n{docs}\n\n"
    "Do the documents above contain enough information to answer the question? Answer Yes or No."
)


def format_docs(docs, title_quotes=True):
    """Search-R1 _passages2string: 'Doc {i}(Title: {title}) {text}\\n' (note: no space before '(').
    In Search-R1 the title is the first line of the wiki-18 'contents' field; with title_quotes=True we
    reproduce the quoted form ("Title") that corpus line is believed to use. setup.sh prints a real corpus
    line so this can be confirmed; set TITLE_QUOTES=0 if the corpus has no quotes."""
    out = ""
    for i, d in enumerate(docs):
        t = f'"{d["title"]}"' if title_quotes else d["title"]
        out += f"Doc {i+1}(Title: {t}) {d['text']}\n"
    return out


def information_block(docs, title_quotes=True):
    """Exactly the observation Search-R1 appends after a search call."""
    return f"\n\n<information>{format_docs(docs, title_quotes).strip()}</information>\n\n"


def user_message(question):
    return SEARCH_R1_PROMPT.format(question=question)
