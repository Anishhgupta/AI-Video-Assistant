
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import hashlib

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache" / "transcripts"

CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_cache_path(source: str, language: str = "english"):
    parsed = urlparse(source)

    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.strip("/")

    elif parsed.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com"):
        video_id = parse_qs(parsed.query).get("v", [None])[0]

    else:
        video_id = None

    if not video_id:
        source_path = Path(source).expanduser()
        if source_path.is_file():
            stat = source_path.stat()
            identity = (
                f"{source_path.resolve()}:{stat.st_size}:"
                f"{stat.st_mtime_ns}"
            )
        else:
            identity = source

        video_id = hashlib.sha256(
            identity.encode("utf-8")
        ).hexdigest()[:16]

    safe_language = "".join(
        c if c.isalnum() else "_"
        for c in language.lower()
    )

    return CACHE_DIR / f"{video_id}_{safe_language}.txt"


def load_cached_transcript(source: str, language: str = "english"):
    cache_path = get_cache_path(source, language)

    if cache_path.exists():
        transcript = cache_path.read_text(encoding="utf-8")

        if transcript.strip():
            print("Loading cached transcript...")
            return transcript

    return None


def save_transcript(
    source: str,
    transcript: str,
    language: str = "english"
):
    if not transcript.strip():
        return

    cache_path = get_cache_path(source, language)

    cache_path.write_text(
        transcript,
        encoding="utf-8"
    )

    print("Transcript saved to cache.")
