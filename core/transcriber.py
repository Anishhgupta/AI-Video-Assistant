import whisper
import os
import requests
from pydub import AudioSegment
from dotenv import load_dotenv

load_dotenv()

# Whisper configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
_model = None

# Sarvam configuration
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = "saaras:v4"
SARVAM_PIECE_SECONDS = 25


def load_model():
    global _model

    if _model is None:
        print("Loading Whisper model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded.")

    return _model


def transcribe_chunk_whisper(
    chunk_path: str, translate: bool = False
) -> str:

    model = load_model()
    task = "translate" if translate else "transcribe"

    result = model.transcribe(chunk_path, task=task)

    return result["text"]


def send_to_sarvam(
    piece_path: str, translate: bool = False
) -> str:

    headers = {
        "api-subscription-key": SARVAM_API_KEY
    }

    data = {
        "model": SARVAM_MODEL,
        "mode": "translate" if translate else "transcribe"
    }

    with open(piece_path, "rb") as f:
        files = {
            "file": (
                os.path.basename(piece_path),
                f,
                "audio/wav"
            )
        }

        response = requests.post(
            SARVAM_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120
        )

    if not response.ok:
        print(f"Sarvam API error: {response.status_code}")
        print(response.text)
        response.raise_for_status()

    return response.json()["transcript"]


def transcribe_chunk_sarvam(
    chunk_path: str, translate: bool = False
) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError("SARVAM_API_KEY not found in .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = ""

    total_pieces = (len(audio) + piece_ms - 1) // piece_ms

    for i, start in enumerate(range(0, len(audio), piece_ms)):

        piece = audio[start:start + piece_ms]

        piece_path = (
            f"{os.path.splitext(chunk_path)[0]}_sv_{i}.wav"
        )

        try:
            piece.export(piece_path, format="wav")

            print(f"Sarvam piece {i+1}/{total_pieces}...")

            full_text += send_to_sarvam(
                piece_path, translate=translate
            ) + " "

        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return full_text.strip()


def transcribe_chunk(
    chunk_path: str,
    translate: bool = False,
    language: str = "english"
) -> str:

    if language.lower() in ["hindi", "hinglish"]:
        return transcribe_chunk_sarvam(
            chunk_path, translate=translate
        )

    return transcribe_chunk_whisper(
        chunk_path, translate=translate
    )


def transcribe_all(
    chunks: list,
    translate: bool = False,
    language: str = "english"
) -> str:

    full_transcript = ""

    engine = (
        "Sarvam AI"
        if language.lower() in ["hindi", "hinglish"]
        else "Whisper"
    )

    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):

        print(f"Transcribing chunk {i+1}/{len(chunks)}...")

        full_transcript += transcribe_chunk(
            chunk,
            translate=translate,
            language=language
        )

        full_transcript += "\n"

    print("Transcription complete.")

    return full_transcript.strip()