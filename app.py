"""Streamlit frontend for the existing AI Video Assistant backend.

Run from the project root: streamlit run app.py
"""

import hashlib
import json
import logging
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_audio
from utils.transcript_cache import load_cached_transcript, save_transcript
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_all
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

ANALYSIS_CACHE_DIR = BASE_DIR / "cache" / "analyses" / "v1"
UPLOAD_DIR = BASE_DIR / "cache" / "uploads"

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    :root {
        --bg: #0b0b13;
        --panel: #151522;
        --border: #2b2b41;
        --purple: #a78bfa;
        --cyan: #67e8f9;
    }
    .stApp { background: var(--bg); color: #ececf6; }
    [data-testid="stSidebar"] {
        background: #11111c;
        border-right: 1px solid var(--border);
    }
    h1, h2, h3 { font-family: 'Syne', sans-serif; }
    .hero {
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: clamp(2.1rem, 4vw, 3.4rem);
        line-height: 1.12;
        background: linear-gradient(115deg, #fff 10%, var(--purple) 55%, var(--cyan));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .eyebrow {
        font-family: 'JetBrains Mono', monospace;
        color: #aaaac8;
        font-size: .75rem;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin: .55rem 0 1.35rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: var(--border);
        border-radius: 12px;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(120deg, #7c3aed, #5b21b6);
        border: 0;
        color: white;
        font-weight: 700;
        border-radius: 9px;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        background: var(--panel);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Keep the current analysis and its RAG chain through Streamlit reruns.
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_source" not in st.session_state:
    st.session_state.active_source = None
if "chat_closed" not in st.session_state:
    st.session_state.chat_closed = False


def cache_path_for(transcript: str) -> Path:
    transcript_id = hashlib.sha256(transcript.encode("utf-8")).hexdigest()
    return ANALYSIS_CACHE_DIR / f"{transcript_id}.json"


def read_analysis_cache(transcript: str) -> dict:
    path = cache_path_for(transcript)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_analysis_cache(transcript: str, data: dict) -> None:
    path = cache_path_for(transcript)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def save_upload(uploaded_file) -> str:
    """A stable filename lets local-file transcript caching work on reruns."""
    content = uploaded_file.getvalue()
    if not content:
        raise ValueError("The uploaded file is empty.")
    fingerprint = hashlib.sha256(content).hexdigest()
    suffix = Path(uploaded_file.name).suffix.lower()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{fingerprint}{suffix}"
    if not destination.exists():
        destination.write_bytes(content)
    return str(destination)


def resolve_source(input_type: str, url: str, uploaded, local_path: str) -> str:
    if input_type == "YouTube URL":
        source = url.strip()
        host = (urlparse(source).hostname or "").lower()
        if host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}:
            raise ValueError("Enter a valid YouTube URL.")
        return source
    if input_type == "Upload file":
        if uploaded is None:
            raise ValueError("Please choose a file to upload.")
        return save_upload(uploaded)
    local_file = Path(local_path.strip()).expanduser()
    if not local_file.is_file():
        raise ValueError("Enter an existing local audio/video file path.")
    return str(local_file.resolve())


def friendly_error(error: Exception) -> str:
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(response, "status_code", None)
    details = str(error).lower()
    if status == 429 or "rate limit" in details:
        return "The API rate limit was reached. Retry after the provider's recovery period. Completed cached stages will be reused."
    if status == 413 or "request too large" in details:
        return "The API rejected a large request. Check the summarization chunk/reduction limits."
    if status == 402:
        return "This API account has no available budget or requires billing activation."
    if status in (401, 403):
        return "API authentication or permission failed. Check your environment variables and account access."
    return f"{type(error).__name__}: {str(error)[:250]}"


def process_video(source: str, language: str, status) -> dict:
    status.write("**1/5** Checking transcript cache...")
    transcript = load_cached_transcript(source, language)
    if transcript is None:
        status.write("Downloading/processing audio and transcribing with Whisper...")
        chunks = process_audio(source)
        transcript = transcribe_all(chunks, language=language)
        if not transcript.strip():
            raise ValueError("Transcription produced no text.")
        save_transcript(source, transcript, language)
    else:
        status.write("Reusing saved transcript — skipped audio processing and Whisper.")

    cached = read_analysis_cache(transcript)

    status.write("**2/5** Creating or loading summary...")
    if not cached.get("summary"):
        cached["summary"] = summarize(transcript)  # Uses backend summary cache.
        save_analysis_cache(transcript, cached)
    else:
        status.write("Reusing previously generated summary.")

    status.write("**3/5** Creating or loading title...")
    if not cached.get("title"):
        # Match working main.py: title is generated from the summary.
        cached["title"] = generate_title(cached["summary"])
        save_analysis_cache(transcript, cached)
    else:
        status.write("Reusing previously generated title.")

    status.write("**4/5** Extracting or loading insights...")
    insight_keys = ("action_items", "key_decisions", "open_questions")
    if not all(key in cached for key in insight_keys):
        # One combined Groq extraction pass, not three independent passes.
        extracted = extract_all(transcript)
        cached["action_items"] = extracted["action_items"]
        cached["key_decisions"] = extracted["key_decisions"]
        cached["open_questions"] = extracted["unresolved_questions"]
        save_analysis_cache(transcript, cached)
    else:
        status.write("Reusing previously extracted insights — no extraction API calls.")

    status.write("**5/5** Loading video-specific RAG database...")
    try:
        rag_chain = load_rag_chain(transcript, summary=cached["summary"])
        status.write("Reusing indexed ChromaDB collection.")
    except FileNotFoundError:
        rag_chain = build_rag_chain(transcript, summary=cached["summary"])
        status.write("Created a new video-specific ChromaDB collection.")

    return {
        "title": cached["title"],
        "transcript": transcript,
        "summary": cached["summary"],
        "action_items": cached["action_items"],
        "key_decisions": cached["key_decisions"],
        "open_questions": cached["open_questions"],
        "rag_chain": rag_chain,
    }


# Sidebar inputs
with st.sidebar:
    st.markdown("### 🎬 AI Video Assistant")
    st.caption("VIDEO INTELLIGENCE · GROQ + WHISPER + RAG")
    st.divider()
    input_type = st.radio("Input source", ["YouTube URL", "Upload file", "Local file path"])
    youtube_url = ""
    uploaded_file = None
    local_path = ""
    if input_type == "YouTube URL":
        youtube_url = st.text_input("YouTube URL", placeholder="https://youtu.be/...")
    elif input_type == "Upload file":
        uploaded_file = st.file_uploader(
            "Audio or video file",
            type=["mp3", "m4a", "wav", "mp4", "mov", "mkv", "webm"],
        )
    else:
        local_path = st.text_input("Path on this computer", placeholder=r"D:\Videos\lecture.mp4")
        st.caption("Local paths only work when Streamlit runs on that computer.")
    language = st.selectbox("Language", ["english", "hinglish"])
    analyze = st.button("⚡ Analyse video", type="primary", use_container_width=True)
    if st.session_state.result is not None:
        st.divider()
        st.success("Video analysis loaded")
        st.caption("Chat questions use the existing RAG chain and do not reprocess the video.")

st.markdown('<div class="hero">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="eyebrow">Transcribe · Summarise · Extract · Ask questions</div>',
    unsafe_allow_html=True,
)

if analyze:
    try:
        source = resolve_source(input_type, youtube_url, uploaded_file, local_path)
        if st.session_state.active_source == (source, language) and st.session_state.result:
            st.info("This video is already loaded. Continue chatting below.")
        else:
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.chat_closed = False
            with st.status("Analysing your video...", expanded=True) as status:
                try:
                    result = process_video(source, language, status)
                except Exception:
                    status.update(label="Analysis stopped", state="error", expanded=True)
                    raise
                status.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state.result = result
            st.session_state.active_source = (source, language)
            st.rerun()
    except Exception as error:
        logging.exception("AI Video Assistant analysis failed")
        st.error(friendly_error(error))

result = st.session_state.result
if result is None:
    with st.container(border=True):
        st.markdown("### Ready to analyse")
        st.write("Paste a YouTube link, upload a video/audio file, or select a local path from the sidebar.")
        st.caption("The first run processes the video; later runs reuse saved transcripts, summaries, and insights.")
else:
    st.subheader(result["title"])

    summary_col, transcript_col = st.columns([3, 2], gap="medium")
    with summary_col:
        with st.container(border=True):
            st.markdown("#### 📋 Summary")
            st.markdown(result["summary"])
            st.download_button(
                "Download summary",
                data=result["summary"],
                file_name="video_summary.md",
                mime="text/markdown",
            )
    with transcript_col:
        with st.container(border=True):
            st.markdown("#### 📝 Transcript")
            st.caption(f"{len(result['transcript']):,} characters")
            with st.expander("View full transcript"):
                st.text_area("Transcript text", result["transcript"], height=320, label_visibility="collapsed")
            st.download_button(
                "Download transcript",
                data=result["transcript"],
                file_name="video_transcript.txt",
                mime="text/plain",
            )

    st.markdown("### Extracted insights")
    a, b, c = st.columns(3, gap="medium")
    for column, heading, key in [
        (a, "✅ Action items", "action_items"),
        (b, "🔑 Key decisions", "key_decisions"),
        (c, "❓ Open questions", "open_questions"),
    ]:
        with column:
            with st.container(border=True):
                st.markdown(f"#### {heading}")
                st.markdown(result[key])

    st.divider()
    st.markdown("### 💬 Chat with this video")
    st.caption("Answers use retrieved transcript passages. Type `exit`, `quit`, or `0` to end the chat without an API call.")

    if st.session_state.chat_closed:
        st.success("Chat ended. Your video analysis is still available.")
        if st.button("↩️ Start New Chat", type="primary"):
            st.session_state.chat_closed = False
            st.session_state.chat_history = []
            st.rerun()
    else:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask something about the video (exit / quit / 0 to end)...")
        if question and question.strip():
            question = question.strip()

            if question.lower() in {"exit", "quit", "0"}:
                st.session_state.chat_closed = True
                st.session_state.chat_history = []
                st.rerun()

            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.spinner("Searching transcript and generating answer..."):
                try:
                    answer = ask_question(result["rag_chain"], question)
                except Exception as error:
                    logging.exception("RAG question failed")
                    answer = friendly_error(error)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()
