import streamlit as st

from evaluator import evaluate_answer
from rag_utils import retrieve_context


st.set_page_config(page_title="Answer Evaluator", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1100px; padding-top: 2.4rem; padding-bottom: 3rem; }
    .eyebrow { color: #56708f; font-size: .78rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
    .intro { color: #526173; font-size: 1.05rem; max-width: 760px; }
    .stApp div[data-testid="stMetric"] {
        background: #e8f1ff !important;
        border: 1px solid #bfd5f3;
        padding: 1rem 1.2rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="eyebrow">Local learning tool</div>', unsafe_allow_html=True)
st.title("Answer Evaluator")
st.markdown(
    '<p class="intro">Compare a student response with an expected answer and optional course notes. '
    'Your text is processed by a locally loaded sentence embedding model.</p>',
    unsafe_allow_html=True,
)

with st.expander("How evaluation works"):
    st.markdown(
        "- Add the question and the student's response.\n"
        "- Add an expected answer, course notes, or both.\n"
        "- If notes are provided, the app selects the paragraph most similar to the question.\n"
        "- It compares semantic similarity and returns a rough score from 0 to 10."
    )
    st.caption(
        "This project does not train a grading model. Scores are heuristic and should be reviewed; "
        "they do not prove that an answer is factually correct or complete."
    )

st.subheader("1. Enter the question and response")
with st.form("answer_form"):
    question = st.text_area(
        "Question",
        placeholder="For example: What is the difference between supervised and unsupervised learning?",
        height=90,
    )
    student_answer = st.text_area(
        "Student answer",
        placeholder="Paste the answer you want to evaluate.",
        height=150,
    )

    st.subheader("2. Add comparison material")
    reference_answer = st.text_area(
        "Expected answer or marking guide",
        placeholder="Describe the key ideas a correct response should include.",
        help="Recommended. This is the answer to compare against, not the student's answer.",
        height=130,
    )
    knowledge_text = st.text_area(
        "Relevant course notes (optional)",
        placeholder="Paste trusted notes or textbook excerpts. Separate passages with a blank line.",
        help="The app retrieves the single passage most similar to the question. It does not read PDF files directly.",
        height=170,
    )
    submitted = st.form_submit_button("Evaluate response", type="primary", use_container_width=True)

if submitted:
    if not question.strip():
        st.error("Enter a question first.")
    elif not student_answer.strip():
        st.error("Enter the student's answer first.")
    elif not reference_answer.strip() and not knowledge_text.strip():
        st.error("Add an expected answer, course notes, or both for comparison.")
    else:
        with st.spinner("Comparing the response with the provided material…"):
            passages = [part.strip() for part in knowledge_text.split("\n\n") if part.strip()]
            context = retrieve_context(question, passages) if passages else ""
            result = evaluate_answer(student_answer, context, reference_answer)

        st.divider()
        st.subheader("Evaluation")
        left, right = st.columns([1, 2], vertical_alignment="center")
        with left:
            st.metric("Similarity score", f"{result['score']:.2f} / 10")
            st.progress(min(max(result["score"] / 10, 0.0), 1.0))
        with right:
            st.markdown("**Feedback**")
            st.write(result["feedback"])
            st.caption(result["method"])

        if context:
            with st.expander("Show the retrieved course note"):
                st.write(context)
