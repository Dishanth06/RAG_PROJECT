from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


model = SentenceTransformer("all-MiniLM-L6-v2")


def evaluate_answer(student, context="", reference_answer=""):
    """Return an explainable similarity heuristic on a 0–10 scale."""
    targets = [text for text in (reference_answer, context) if text and text.strip()]
    embeddings = model.encode([student, *targets])
    similarities = cosine_similarity([embeddings[0]], embeddings[1:])[0]
    similarities = [max(0.0, min(1.0, float(value))) for value in similarities]

    # Give the teacher-provided reference answer more weight when available.
    if reference_answer.strip() and context.strip():
        score = 0.7 * similarities[0] + 0.3 * similarities[1]
    else:
        score = similarities[0]
    score = round(score * 10, 2)

    if score >= 8:
        feedback = "Strong semantic match. Review the answer for factual correctness and completeness."
    elif score >= 6:
        feedback = "Somewhat close. Check whether important ideas or details are missing."
    elif score >= 4:
        feedback = "Limited match. The answer may need clearer or more relevant explanation."
    else:
        feedback = "Low match. Check whether the answer addresses the question and the expected concepts."

    if reference_answer.strip() and context.strip():
        method = "Similarity heuristic: reference answer is weighted 70% and retrieved note 30%."
    elif reference_answer.strip():
        method = "Similarity heuristic comparing the student answer with the reference answer."
    else:
        method = "Similarity heuristic comparing the student answer with the retrieved note."

    return {
        "score": score,
        "feedback": feedback,
        "method": method,
    }
