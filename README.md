---
title: LinkedIn Profile RAG Agent
emoji: 🔗
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.0.0"
app_file: app.py
pinned: false
license: mit
---

# LinkedIn Profile RAG Agent

An agentic chatbot built with **LangGraph** that answers questions about a LinkedIn profile using **Retrieval-Augmented Generation (RAG)** and **chapter summarizing**.

## Architecture

```
User Message
     │
     ▼
┌──────────┐     ┌───────────┐     ┌───────────┐
│ Retrieve │────▶│   Agent   │────▶│   Tools   │
│  (FAISS) │     │ (Gemini)  │◀────│ (2 tools) │
└──────────┘     └───────────┘     └───────────┘
                      │
                      ▼
              Chapter-structured
              answer + source docs
```

## Features

- **RAG** — LinkedIn PDF and summary indexed in FAISS vector store
- **Chapter Summarizing** — responses are structured into labeled chapters
- **Source Documents** — original retrieved chunks are shown with every answer
- **Feedback Tool** — users can correct or improve the system in real time
- **Unknown Question Tool** — unanswerable questions are logged for improvement
- **LangGraph** — explicit agent loop with retrieve → agent → tools → agent cycle

## Required Files

Place these files alongside `app.py` before deploying:

| File | Description |
|------|-------------|
| `linkedin.pdf` | Your LinkedIn PDF export |
| `summary.txt` | A short bio/summary text |

## Environment Variables (HuggingFace Secrets)

| Variable | Description |
|----------|-------------|
| `GOOGLE_API_KEY` | Gemini API key (Google AI Studio) |

## Local Setup

```bash
pip install -r requirements.txt
# Add GOOGLE_API_KEY to .env
python app.py
```

## HuggingFace Deployment

1. Create a new **Space** (SDK: Gradio)
2. Upload `app.py`, `requirements.txt`, `linkedin.pdf`, `summary.txt`
3. Add `GOOGLE_API_KEY` in Space → Settings → Repository secrets
4. The Space will build and launch automatically
