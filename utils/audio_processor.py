
import os
import yt_dlp
from pydub import AudioSegment


DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_yt_audio(url: str) -> str:
    """Download YouTube audio and convert it to WAV."""

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(title)s.%(ext)s"
    )

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],

        # Enable Deno for YouTube JavaScript challenges
        "js_runtimes": {
            "deno": {}
        },

        # Retry temporary download failures
        "retries": 3,
        "fragment_retries": 3,

        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

        filename = (
            os.path.splitext(ydl.prepare_filename(info))[0]
            + ".wav"
        )

    return filename


def convert_to_wav(audio_file: str) -> str:
    """Convert a local audio/video file to mono 16 kHz WAV."""

    output_path = (
        os.path.splitext(audio_file)[0]
        + "_converted.wav"
    )

    audio = AudioSegment.from_file(audio_file)

    audio = audio.set_channels(1).set_frame_rate(16000)

    audio.export(output_path, format="wav")

    return output_path


def chunk_audio(wav_path: str, chunk_minute: int = 10) -> list:
    """Split WAV audio into smaller chunks."""

    audio = AudioSegment.from_wav(wav_path)

    chunk_ms = chunk_minute * 60 * 1000

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):

        chunk = audio[start:start + chunk_ms]

        chunk_path = f"{wav_path}_chunk_{i}.wav"

        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)

    return chunks


def process_audio(source: str) -> list:
    """Process a YouTube URL or local file into audio chunks."""

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL. Downloading audio...")

        wav_path = download_yt_audio(source)

    else:

        print("Detected local file. Converting to WAV...")

        wav_path = convert_to_wav(source)

    print("Splitting audio into chunks...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready - {len(chunks)} chunk(s) created")

    return chunks
