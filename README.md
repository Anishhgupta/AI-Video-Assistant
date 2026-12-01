# 🎬 AI Video Assistant

**Transcribe, summarize, extract insights, and ask questions about YouTube videos and local media.** An end-to-end Streamlit application using Whisper, Groq, LangChain, Jina Embeddings, and ChromaDB.

> **Project status:** Locally tested with several videos. Public deployment is not yet verified. Model-generated summaries and answers can contain transcription mistakes, missed facts, or unsupported interpretations.

## Features

- **Flexible input:** YouTube URLs, local file paths, or uploaded audio/video files.
- **Whisper transcription:** Downloads or extracts audio and transcribes it locally.
- **Caching:** Reuses transcripts, partial/final summaries, analysis results, and previously indexed video documents.
- **Long-video summarization:** Hierarchical map/reduce summary generation for limited API throughput.
- **Combined extraction:** Identifies action items, key decisions, and open questions in one pass over transcript sections.
- **Ask the video:** Video-specific Chroma collections with Jina embeddings and hybrid transcript retrieval; responses generated with Groq.
- **Streamlit interface:** Dark UI, transcript/summary downloads, chat history, and a local chat exit/restart control.

## Screenshots

Screenshots from the local Streamlit interface (Elden Ring lore example; AI-generated content is illustrative and may not be factually correct).

### Dashboard — summary and transcript

![AI Video Assistant dashboard showing video summary, transcript viewer, and input options](docs/screenshots/01-overview.webp)

### Structured insights — action items, decisions, questions

![Three panels showing action items, key decisions, and open questions](docs/screenshots/02-extracted-insights.webp)

### Transcript-grounded RAG answer

![Chat interface with a grounded answer about Destined Death](docs/screenshots/03-chat-answer.webp)

### Multi-turn Q&A

![Video chat showing multiple Elden Ring lore questions and responses](docs/screenshots/04-rag-conversation.webp)

### Thematic questions

![RAG chatbot discussing philosophical themes of the Golden Order](docs/screenshots/05-philosophy-questions.webp)

## Architecture

![AI Video Assistant architecture diagram](docs/architecture.svg)

**Editable diagram:** [`docs/architecture.mmd`](docs/architecture.mmd) (Mermaid source).

<details>
<summary>View workflow as Mermaid</summary>

```mermaid
flowchart TD
    A[YouTube URL / Video Upload / Local File] --> B{Transcript in cache?}
    B -- No --> C[yt-dlp / pydub + FFmpeg]
    C --> D[Whisper transcription]
    D --> E[Save transcript cache]
    E --> F[Transcript]
    B -- Yes --> F
    F --> G{Analysis in cache?}
    G -- No --> H[Hierarchical map-reduce summary via Groq]
    H --> I[Title generation + combined JSON extraction]
    I --> J[Cache summary and insights]
    J --> K[Streamlit dashboard]
    G -- Yes --> K
    F --> L{Video-specific Chroma collection exists?}
    L -- No --> M[Split transcript + Jina embeddings]
    M --> N[Store video collection in ChromaDB]
    N --> O[Hybrid RAG retriever]
    L -- Yes --> O
    O --> P[Semantic MMR + keyword + neighbor chunks]
    K --> Q[User asks question]
    Q --> P
    P --> R[Retrieved context + cached summary]
    R --> S[Groq answer generation]
    S --> K
```
</details>

**How it works:** Input media is downloaded or loaded, audio is transcribed by Whisper (unless the text is already cached), and a Groq-powered hierarchical chain generates a summary and title. A single structured extraction pass finds actionable items, decisions, and open questions. Transcript chunks are embedded using Jina and stored in an isolated Chroma collection. For each question, the RAG engine searches relevant transcript evidence and supplies that context, optionally alongside the cached summary, to Groq to generate an answer.

> Reusing cached transcripts and indexing reduces repeated work, but **new** videos and **new** chat questions can still use API quota. Accuracy and citation labels depend on transcription and retrieval quality.

## Technology

| Layer | Tools |
| --- | --- |
| UI | Streamlit, Python |
| Video/audio | yt-dlp, pydub, FFmpeg |
| Transcription | OpenAI Whisper (local CPU/GPU inference) |
| LLM | Groq API (`openai/gpt-oss-20b`) |
| Orchestration | LangChain |
| Embeddings | Jina Embeddings v3 (`JINA_API_KEY`) |
| Vector search | ChromaDB; MMR + keyword / neighbor retrieval |
| Configuration | python-dotenv |

## Repository layout

```text
AI-Video-Assistant/
├── app.py                      # Streamlit app
├── main.py                     # Terminal pipeline/chat (optional)
├── core/
│   ├── transcriber.py
│   ├── summarize.py
│   ├── extractor.py
│   ├── rag_engine.py
│   └── vectore_store.py        # Existing filename: 'vectore_store'
├── utils/
│   ├── audio_processor.py
│   └── transcript_cache.py
├── docs/
│   ├── architecture.svg
│   ├── architecture.mmd
│   └── screenshots/
│       ├── 01-overview.webp
│       ├── 02-extracted-insights.webp
│       ├── 03-chat-answer.webp
│       ├── 04-rag-conversation.webp
│       └── 05-philosophy-questions.webp
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

**Not committed:** `.env`, `cache/`, `downloads/`, `vector_db/`, Whisper model files, or user-uploaded media. Those are generated locally. The first run on a video may be slower because these are intentionally not included in the repository.

## Installation (Windows / PowerShell)

### 1. Prerequisites

- Python **3.12** recommended, especially since this project was tested with Python 3.12.
- [Git](https://git-scm.com/downloads).
- **FFmpeg** executable installed and accessible from your terminal (`ffmpeg -version`). `pydub` and Whisper use it to handle media.
- Groq and Jina API keys (see provider consoles for current access limits and billing conditions).

### 2. Clone and set up the project

```powershell
git clone https://github.com/YOUR_USERNAME/AI-Video-Assistant.git
cd AI-Video-Assistant
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks environment activation, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run app.py` instead.

### 3. Set API keys

Edit `.env` (never commit it):

```dotenv
GROQ_API_KEY=your_real_groq_key
JINA_API_KEY=your_real_jina_key
WHISPER_MODEL=small
```

Whisper can run on CPU (using FP32 instead of FP16); larger models can require more RAM and CPU/GPU resources.

### 4. Run

```powershell
streamlit run app.py
```

Or use the command-line experience:

```powershell
python main.py
```

In Streamlit, choose **YouTube URL**, **Upload file**, or **Local file path**, select the language, and click **Analyse video**. After processing, ask questions in the chat. Type `exit`, `quit`, or `0` to end the chat locally without an LLM request.

## API quotas and performance

- Groq limits are determined by your account and selected model; requests can return 429 under heavy use.
- Hierarchical summarization and limited retrieved context reduce the chance of oversized Groq requests.
- Caching avoids repeated transcription, analysis, and embedding work for unchanged transcripts.
- Whisper runs on the machine hosting Streamlit. A public cloud deployment may run out of CPU/RAM or have download restrictions, so **cloud deployment has not yet been verified**.
- This project uses API-based inference for summarization and RAG. Whisper inference is local.

## Limitations / future work

- Whisper may mishear proper names or uncommon terms; aliases and keyword retrieval help but are not perfect.
- Long, cross-chunk relationship questions can still fail, and LLM interpretations may be overconfident.
- Add evaluation tests for factual grounding, plus safer handling of multiple concurrent users if deploying publicly.
- Optional enhancements: source timestamps, BM25 ranking, conversation-aware retrieval, and answer caching.

## Privacy and security

- **Never commit** `.env`, `.streamlit/secrets.toml`, video downloads, cached transcripts, or `vector_db/`.
- Check whether you have permission to download/process particular videos and respect platform rules and copyright.
- If hosting publicly, user-submitted content may be sent to your configured LLM/embedding providers, and all visitors may share your API budget. Consider authentication, quotas, and storage cleanup.

## Author

Built by [Anishhgupta](https://github.com/Anishhgupta). 
