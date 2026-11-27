"""Retrieval-query construction."""


def build_retrieval_query(question: str, reasoning: str | None = None) -> str:
    """Build the initial or post-crop PLIP retrieval query."""
    if not question or not question.strip():
        raise ValueError("question must not be empty")
    if reasoning is None:
        return question
    return f"Question: {question}\nCurrent reasoning: {reasoning}"


def build_evidence_retrieval_query(
    question_stem: str,
    evidence_need: str | None = None,
) -> str:
    """Build the option-free query used by Evidence Need retrieval mode."""
    question = question_stem.strip()
    if not question:
        raise ValueError("question_stem must not be empty")
    if evidence_need is None:
        return question
    evidence = evidence_need.strip()
    if not evidence:
        raise ValueError("evidence_need must not be empty")
    return f"{question}\n{evidence}"
