
# 🎬 AI Video Assistant

**Transcribe, summarize, extract insights, and ask questions about YouTube videos and local media.**

An end-to-end AI-powered Streamlit application built with Whisper, Groq, LangChain, Jina Embeddings, and ChromaDB.

> **Project status:** Working locally and deployed on Streamlit Community Cloud. File uploads successfully support transcription, summarization, and insight extraction. YouTube URL processing currently encounters HTTP 403 on the hosted instance.

## 🚀 Live Demo

**[Launch AI Video Assistant](https://ai-video-assistant-mym5s7idfze65dpmasdmlw.streamlit.app/)**

> Replace the link above with your actual deployed Streamlit URL.

The public demo supports uploading audio and video files for AI-powered analysis.

**Recommended:** Use the file-upload option when testing the deployed application.

### Deployment Status

| Feature | Status |
| --- | --- |
| Streamlit Interface | ✅ Working |
| Audio File Upload | ✅ Working |
| Whisper Transcription | ✅ Working |
| AI Summarization | ✅ Working |
| Key Insights Extraction | ✅ Working |
| RAG-Based Chatbot | 🧪 Cloud verification pending |
| YouTube URL Processing | ⚠️ HTTP 403 on cloud |

> **Note:** YouTube downloads may fail on Streamlit Community Cloud because of restrictions affecting cloud-hosted requests. YouTube URL processing has worked locally, while uploaded files work on the deployed application.

## ✨ Features

- **YouTube and Local Media Support:** Process YouTube URLs, local files, or uploaded audio/video content.
- **Whisper Transcription:** Convert spoken audio into text using OpenAI Whisper.
- **AI-Powered Summarization:** Generate structured summaries using Groq-hosted LLMs.
- **Hierarchical Summarization:** Process longer transcripts using map-reduce summarization.
- **Structured Insight Extraction:** Identify action items, key decisions, and unresolved questions.
- **Retrieval-Augmented Generation:** Ask natural-language questions about video content.
- **Hybrid Retrieval:** Combine semantic similarity, keyword matching, and neighboring transcript chunks.
- **Vector Database:** Store transcript embeddings using Jina and ChromaDB.
- **Intelligent Caching:** Reuse transcripts, summaries, analyses, and embeddings.
- **Interactive Streamlit UI:** Explore summaries, extracted insights, and chat responses.

## 📸 Screenshots

### Dashboard — Summary and Transcript

![AI Video Assistant Dashboard](docs/screenshots/01-overview.webp)

### Structured Insights

![Extracted Action Items, Decisions and Questions](docs/screenshots/02-extracted-insights.webp)

### Transcript-Grounded RAG Answers

![RAG Chat Answer](docs/screenshots/03-chat-answer.webp)

### Multi-Turn Question Answering

![RAG Chat Conversation](docs/screenshots/04-rag-conversation.webp)

### Philosophical and Thematic Questions

![Philosophical Questions](docs/screenshots/05-philosophy-questions.webp)

*Screenshots demonstrate video analysis using Elden Ring lore content. AI-generated responses may contain inaccuracies.*

## 🏗️ System Architecture

![AI Video Assistant Architecture](docs/architecture.svg)

The editable Mermaid diagram is available in [`docs/architecture.mmd`](docs/architecture.mmd).

### Processing Workflow

```mermaid
flowchart TD
    A[YouTube URL / Uploaded File] --> B{Transcript Cached?}

    B -- No --> C[Audio Processing]
    C --> D[FFmpeg and Pydub]
    D --> E[Whisper Transcription]
    E --> F[Save Transcript]

    B -- Yes --> G[Load Transcript]
    F --> G

    G --> H{Analysis Cached?}

    H -- No --> I[Groq Hierarchical Summarization]
    I --> J[Title and Insights Extraction]
    J --> K[Cache Analysis]

    H -- Yes --> L[Streamlit Dashboard]
    K --> L

    G --> M[Text Chunking]
    M --> N[Jina Embeddings]
    N --> O[ChromaDB Vector Store]

    O --> P[Hybrid Retrieval]
    L --> Q[User Question]
    Q --> P

    P --> R[Relevant Transcript Context]
    R --> S[Groq LLM]
    S --> T[Grounded Answer]
    T --> L
```

### How It Works

1. A user provides a YouTube URL or uploads an audio/video file.
2. The application checks for an existing cached transcript.
3. If necessary, audio is extracted, converted, and divided into chunks.
4. Whisper transcribes the audio.
5. Groq generates a structured summary and extracts useful information.
6. The transcript is divided into smaller text chunks and embedded using Jina.
7. ChromaDB stores the embeddings for video-specific retrieval.
8. The user asks a question through the Streamlit chatbot.
9. Hybrid retrieval identifies relevant transcript passages.
10. Groq uses the retrieved context to generate an answer.

## 🛠️ Technology Stack

| Component | Technology |
| --- | --- |
| Programming Language | Python |
| Frontend | Streamlit |
| Speech Recognition | OpenAI Whisper |
| LLM Inference | Groq API |
| LLM Model | openai/gpt-oss-20b |
| LLM Orchestration | LangChain |
| Embeddings | Jina Embeddings v3 |
| Vector Database | ChromaDB |
| Retrieval | Semantic MMR + Keyword Search |
| Audio Processing | yt-dlp, Pydub, FFmpeg |
| Configuration | python-dotenv |

## 📂 Project Structure

```text
AI-Video-Assistant/
├── app.py
├── main.py
│
├── core/
│   ├── transcriber.py
│   ├── summarize.py
│   ├── extractor.py
│   ├── rag_engine.py
│   └── vectore_store.py
│
├── utils/
│   ├── audio_processor.py
│   └── transcript_cache.py
│
├── docs/
│   ├── architecture.svg
│   ├── architecture.mmd
│   └── screenshots/
│       ├── 01-overview.webp
│       ├── 02-extracted-insights.webp
│       ├── 03-chat-answer.webp
│       ├── 04-rag-conversation.webp
│       └── 05-philosophy-questions.webp
│
├── requirements.txt
├── packages.txt
├── .env.example
├── .gitignore
└── README.md
```

Temporary downloads, cached analyses, API keys, and vector database files are excluded from version control.

## ⚙️ Local Installation

### 1. Prerequisites

Ensure you have:

- Python 3.12
- Git
- FFmpeg installed and available in PATH
- Groq API key
- Jina API key

### 2. Clone the Repository

```bash
git clone https://github.com/Anishhgupta/AI-Video-Assistant.git
cd AI-Video-Assistant
```

### 3. Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
JINA_API_KEY=your_jina_api_key
WHISPER_MODEL=small
```

Do not commit your actual API keys.

### 6. Run the Streamlit Application

```powershell
streamlit run app.py
```

Open the displayed local Streamlit URL in your browser.

### 7. Optional: Run the Terminal Version

```powershell
python main.py
```

## 🧠 Retrieval-Augmented Generation

The RAG system uses a hybrid retrieval approach to improve answer quality.

**Semantic retrieval:** Uses Jina embeddings and ChromaDB to locate conceptually relevant transcript passages.

**Keyword retrieval:** Finds passages containing important words, names, and technical terms.

**Neighboring chunks:** Includes surrounding transcript context to reduce information loss.

**Summary-enhanced context:** Uses cached summary information alongside retrieved transcript passages when available.

**Grounded responses:** Instructs the LLM to answer using video evidence and acknowledge missing information.

The system is designed to reduce hallucinations, although generated answers are not guaranteed to be accurate.

## 💾 Intelligent Caching

The application caches:

- Transcripts
- Intermediate and final summaries
- Structured insights
- Vector embeddings
- Video-specific ChromaDB collections

This reduces repeated processing and unnecessary API usage when analyzing previously processed videos.

## ⚠️ Known Deployment Limitations

### YouTube HTTP 403

YouTube audio downloading currently fails on the deployed Streamlit Community Cloud instance with:

```text
ERROR: unable to download video data:
HTTP Error 403: Forbidden
```

The issue may involve restrictions on cloud-hosted YouTube download requests.

**Workaround:** Upload an audio/video file through the application's file-upload option.

YouTube URL processing has worked in local development.

### Whisper Resource Requirements

Whisper transcription runs on the hosting machine.

Large recordings may require significant processing time and memory, especially on CPU-only hosting environments.

### Temporary Cloud Storage

Transcript caches, downloaded audio, and ChromaDB data may be lost when the Streamlit application restarts or is redeployed.

### API Rate Limits

Groq and Jina API usage is subject to provider quotas and rate limits.

A publicly accessible demo may share these limits across multiple visitors.

### RAG Deployment Verification

The RAG pipeline has been tested locally. Cloud-based question answering should be tested separately to verify embedding and vector retrieval functionality.

## 🔮 Future Improvements

- Improve recognition of uncommon names and terminology.
- Introduce BM25-based keyword ranking.
- Add timestamp-based video citations.
- Implement answer caching.
- Improve conversation-aware retrieval.
- Add automated RAG evaluation.
- Improve deployment scalability and storage persistence.
- Investigate more reliable cloud-based YouTube input handling.

## 🔒 Privacy and Security

- API keys are stored in environment variables or Streamlit secrets.
- Sensitive configuration files are excluded using `.gitignore`.
- Downloaded media and cached transcripts are not committed to GitHub.
- Video/audio content may be processed by configured external API providers.
- Users should only process media they are authorized to use.

## 👨‍💻 Author

Developed by [Anishhgupta](https://github.com/Anishhgupta).

**GitHub:** [AI-Video-Assistant](https://github.com/Anishhgupta/AI-Video-Assistant)
