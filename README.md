# DocCheck: RAG document assistant with evaluation

Ask questions about a PDF or text file, get answers with page citations, and measure how often the answers are right.

## Features

- Page-level retrieval using BM25 keyword search
- Two answer modes: search only (no API key) or AI answers with Gemini
- Refuses with "Not found in the document." when support is missing
- Evaluation tab: answer accuracy, retrieval hit rate, refusal accuracy and a failure report
- Built-in sample handbook (fictional) and test questions

## Baseline on the sample data

Search-only mode, 10 questions, 3 retrieved passages:

| Metric | Score |
| --- | --- |
| Answer accuracy | 75% (6 of 8) |
| Retrieval hit rate | 88% (7 of 8) |
| Refusal accuracy | 50% (1 of 2) |

The failures come from the limits of keyword matching, for example a question that paraphrases the document. The sample set is small, so these numbers only illustrate the method.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, choose this repository and set the main file to `app.py`.
3. Optional, for AI answers: in **Advanced settings > Secrets**, add:

```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "gemini-3.8-flash"
```

Never commit the key to the repository. In a public app, visitors use your key's quota; each browser session is limited to 30 model calls, which is not a hard security limit.

## Tests

```bash
pip install pytest
python -m pytest
```

## Limitations

- Scanned (image-only) PDFs are not supported.
- Keyword search misses paraphrased questions; adding embeddings is a natural next step.
- Keyword checks are a simple proxy for correctness, so review the answers as well.
- In AI mode, retrieved text is sent to Google.
