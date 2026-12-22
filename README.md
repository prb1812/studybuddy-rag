# StudyBuddy RAG

Upload your study PDFs and ask questions about them. StudyBuddy finds the most relevant passages and uses them to write an answer.

**Live app:** https://studybuddy-rag.streamlit.app

## Features

- No sign-up or login: open the link and start
- Upload multiple PDFs and ask questions across all of them
- View the source passages behind each answer
- File checks: PDF type, size (50 MB max) and page count (1000 max)
- Documents stay private to your browser tab and are cleared when the session ends

## How it works

1. Text is extracted from each PDF with PyMuPDF.
2. The text is split into overlapping chunks (900 characters, 150 overlap).
3. Each chunk is embedded with `all-MiniLM-L6-v2`.
4. The embeddings are stored in an in-memory FAISS index for your session.
5. The 5 chunks closest to your question are sent to a Groq model (`openai/gpt-oss-120b`), which writes the answer.

## Tech stack

Python, Streamlit, PyMuPDF, LangChain text splitters, Sentence Transformers, FAISS and Groq.

## Setup

You need Python 3.13 and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/prb1812/studybuddy-rag.git
cd studybuddy-rag
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_groq_api_key
# Optional: use a different Groq model
# GROQ_MODEL=openai/gpt-oss-120b
```

Run the app:

```bash
streamlit run app.py
```

The embedding model starts loading after the page appears, so an upload made right away may take longer. If `.env` has no valid Groq key, the app cannot answer questions.

## Deploying on Streamlit Community Cloud

1. Push the repository to GitHub.
2. Create an app on [share.streamlit.io](https://share.streamlit.io) with `app.py` as the main file.
3. Add `GROQ_API_KEY = "your_key"` under **Settings → Secrets**.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Interface and chat |
| `ingest.py` | PDF processing, search and answer generation |
| `test_security.py` | Security checks |
| `requirements.txt` | Dependencies |
| `.streamlit/config.toml` | Turns off the Streamlit file watcher |

## Troubleshooting

| Problem | What to try |
|---|---|
| `model_not_found` | Set `GROQ_MODEL` to a model currently listed by Groq |
| `No module named 'torchvision'` in the terminal | Set `fileWatcherType = "none"` under `[server]` in `.streamlit/config.toml` |
| Code changes do not show | Restart the app, since the file watcher is off |
| Documents disappeared | Uploads are not saved after the session ends, so upload them again |

## Security

Keep `.env`, API keys and other secrets out of Git.

The app has no login, so anyone with the link can use it and your Groq quota.
