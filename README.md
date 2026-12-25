# Offline RAG Answer Evaluator

A Streamlit application for comparing a student's response with an expected answer and optional course notes. It uses the `all-MiniLM-L6-v2` sentence-transformer and cosine similarity to produce a rough score from 0 to 10.

## How it works

1. Enter a question and the student's answer.
2. Add an expected answer or marking guide. This is the recommended comparison source.
3. Optionally paste course notes. The app separates notes at blank lines and retrieves the one paragraph whose embedding is most similar to the question.
4. The app compares the student response with the provided material and displays a similarity score and brief feedback.

When both an expected answer and a retrieved note are available, the score weights similarity to the expected answer at 70% and similarity to the note at 30%. If only one source is available, it uses that source. Similarities are clamped to the 0–1 range and scaled to 0–10.

The score is a heuristic. It is not a percentage of correctness, does not reliably check facts or completeness, and is not a calibrated grade. Review results before using them for assessment. Answers with different wording can be correct even when their similarity is modest.

## What to provide

- **Question:** the prompt being answered.
- **Student answer:** the response to assess.
- **Expected answer or marking guide:** key ideas a correct response should include. Keep it focused on the question and include acceptable paraphrases where useful.
- **Relevant course notes (optional):** trusted material related to the question. Paste text into the app and separate distinct passages with a blank line. Short, focused passages help retrieval.

The app currently accepts pasted text. It does not ingest PDF files or save a document collection between uses.

## Training

There is no project-specific training step in this repository. There is no `train.py`, training dataset, grading model, or saved retrieval index. The sentence-transformer is pretrained and used as-is. Expected answers and notes are comparison material; they do not train the model.

To build a true trained grader, a future version would need a labeled dataset with questions, expected answers, student responses, and teacher-assigned scores on a defined scale, plus a training and validation pipeline. That functionality is not included here.

## Setup on NixOS

The repository includes a Nix flake development shell with Python and the C++ runtime needed by compiled packages such as NumPy:

```bash
nix develop
uv sync
```

The first model load may need internet access to download `all-MiniLM-L6-v2`. Once its files are cached locally, model inference can run offline. The app does not call an external LLM or grading API.

## Run

From the project directory, inside the environment:

```bash
uv run streamlit run app.py
```

Open the local URL printed by Streamlit. Fill in the question and student answer, add an expected answer or course notes, then select **Evaluate response**. Expand **Show the retrieved course note** to inspect the passage used by retrieval. `uv run` uses the project environment created by `uv sync`.

## Project files

```text
app.py          Streamlit interface and evaluation flow
rag_utils.py    Question-to-note retrieval using sentence embeddings
evaluator.py    Similarity score and feedback
pyproject.toml   Project metadata and dependencies managed by uv
uv.lock          Locked dependency versions for reproducible installs
flake.nix       Nix development shell
```
