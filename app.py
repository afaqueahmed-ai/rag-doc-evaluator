import pandas as pd
import requests
import streamlit as st

import rag

SAMPLE_DOCUMENT = "sample_data/handbook.txt"
SAMPLE_QUESTIONS = "sample_data/eval_questions.csv"
SESSION_LIMIT = 30  # model calls per visitor session, to protect the owner's quota


def secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


@st.cache_resource(max_entries=5, show_spinner="Reading document...")
def build_index(name, data):
    return rag.BM25(rag.make_chunks(rag.load_pages(name, data)))


st.set_page_config(page_title="DocCheck", page_icon="📄", layout="wide")
st.title("📄 DocCheck")
st.caption("Ask questions about a document, get page citations, and measure how often the answers are right.")

api_key = secret("GEMINI_API_KEY")
model = secret("GEMINI_MODEL", "gemini-3.8-flash")

with st.sidebar:
    st.header("Setup")
    upload = st.file_uploader("Upload a PDF or text file", type=["pdf", "txt"])
    modes = ["Search only (no API key)"] + (["AI answers (Gemini)"] if api_key else [])
    mode = st.radio("Answer mode", modes, index=len(modes) - 1)
    top_k = st.slider("Passages to retrieve", 1, 6, 3)
    if mode.startswith("AI"):
        st.info("Retrieved passages and your question are sent to Google. Do not upload private documents.")
    elif not api_key:
        st.info("Add GEMINI_API_KEY in the app secrets to enable AI answers.")

try:
    if upload:
        name, data = upload.name, upload.getvalue()
    else:
        with open(SAMPLE_DOCUMENT, "rb") as handle:
            name, data = SAMPLE_DOCUMENT, handle.read()
        st.info("Using the built-in sample: a handbook for a fictional institute.")
    index = build_index(name, data)
except Exception:
    st.error("This file could not be read. Try another PDF or text file.")
    st.stop()

if not index.chunks:
    st.error("No text was found. Scanned image PDFs are not supported.")
    st.stop()


def answer(question, hits):
    if not mode.startswith("AI"):
        return rag.extractive_answer(question, hits)
    used = st.session_state.get("calls", 0)
    if used >= SESSION_LIMIT:
        raise RuntimeError("Session limit for AI answers reached.")
    st.session_state["calls"] = used + 1
    return rag.llm_answer(question, hits, api_key, model)


ask_tab, eval_tab = st.tabs(["Ask", "Evaluate"])

with ask_tab:
    with st.form("ask"):
        question = st.text_input("Your question", placeholder="What is the minimum attendance?")
        submitted = st.form_submit_button("Ask")
    if submitted and question.strip():
        hits = index.search(question, top_k)
        try:
            st.markdown("#### Answer")
            st.write(answer(question, hits))
        except (RuntimeError, requests.RequestException) as error:
            st.error(str(error) if isinstance(error, RuntimeError) else "Could not reach the model.")
        for chunk in hits:
            with st.expander(f"Source: page {chunk.page}"):
                st.text(chunk.text)

with eval_tab:
    st.write(
        "Upload a CSV with the columns `question`, `expected_keywords` (separated by `;`) and "
        "`expected_page`. Leave the last two empty for questions the document cannot answer."
    )
    test_file = st.file_uploader("Test questions (CSV)", type=["csv"])
    if test_file is None and upload:
        st.info("Upload test questions written for your document.")
    elif st.button("Run evaluation"):
        try:
            table = pd.read_csv(test_file or SAMPLE_QUESTIONS, dtype=str).fillna("")
            if "question" not in table.columns:
                raise ValueError("The CSV needs a 'question' column.")
            rows = table.head(SESSION_LIMIT).to_dict("records")
            with st.spinner("Evaluating..."):
                results = rag.evaluate(rows, index, answer, top_k)
        except (RuntimeError, ValueError, requests.RequestException) as error:
            st.error(f"Evaluation stopped: {error}")
        else:
            for column, (label, value) in zip(st.columns(3), rag.summarize(results).items()):
                column.metric(label, "n/a" if value is None else f"{value:.0%}")
            report = pd.DataFrame(results)
            failures = report[~report["correct"]]
            st.subheader(f"Failure report ({len(failures)} of {len(report)})")
            if failures.empty:
                st.success("No failures in this test set.")
            else:
                st.dataframe(failures[["question", "failure_reason", "answer"]], hide_index=True)
            st.download_button("Download full results", report.to_csv(index=False), "results.csv", "text/csv")
