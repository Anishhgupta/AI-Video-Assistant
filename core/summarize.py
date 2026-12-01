
import os
import re
import time
import hashlib
from pathlib import Path

from dotenv import load_dotenv
from groq import RateLimitError, APIStatusError
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

CACHE_DIR = BASE_DIR / "cache" / "summaries" / "v2"
MAX_REDUCE_CHARS = 4000

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env")


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0,
    max_tokens=1000,
    reasoning_effort="low",
    max_retries=0
)


def get_retry_delay(error):
    response = getattr(error, "response", None)
    headers = response.headers if response is not None else {}

    retry_after = headers.get("retry-after")

    if retry_after:
        try:
            return max(1.0, float(retry_after) + 2)
        except (TypeError, ValueError):
            pass

    match = re.search(
        r"Please try again in\s+"
        r"(?:(\d+)h)?"
        r"(?:(\d+)m)?"
        r"(\d+(?:\.\d+)?)s",
        str(error),
        re.IGNORECASE
    )

    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2) or 0)
        seconds = float(match.group(3))

        return hours * 3600 + minutes * 60 + seconds + 2

    return 60.0


def invoke_with_retry(chain, inputs, max_retries=5):
    for attempt in range(max_retries + 1):
        try:
            return chain.invoke(inputs)

        except RateLimitError as error:
            if attempt == max_retries:
                raise

            delay = get_retry_delay(error)

            if delay > 120:
                raise RuntimeError(
                    f"Groq rate limit requires approximately "
                    f"{delay:.1f} seconds to recover."
                ) from error

            print(
                f"Groq rate limit reached. "
                f"Retrying in {delay:.1f} seconds..."
            )

            time.sleep(delay)

        except APIStatusError as error:
            if error.status_code == 413:
                raise RuntimeError(
                    "Groq rejected an oversized request. "
                    "Reduce MAX_REDUCE_CHARS or the input chunk size."
                ) from error

            raise


def get_hash(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def cached_invoke(chain, text: str, cache_path: Path) -> str:
    if cache_path.exists():
        cached = cache_path.read_text(
            encoding="utf-8"
        ).strip()

        if cached:
            return cached

    result = invoke_with_retry(
        chain,
        {"text": text}
    ).strip()

    if not result:
        raise ValueError("Groq returned an empty summary.")

    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cache_path.write_text(
        result,
        encoding="utf-8"
    )

    return result


def split_transcript(transcript: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    if not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    transcript_hash = get_hash(transcript)
    cache_dir = CACHE_DIR / transcript_hash
    final_cache = cache_dir / "final_summary.txt"

    if final_cache.exists():
        cached = final_cache.read_text(
            encoding="utf-8"
        ).strip()

        if cached:
            print("Loading cached summary...")
            return cached

    # Step 1: Map summarization
    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize this portion of a video transcript "
            "concisely. Preserve important events, names, "
            "explanations, and details. "
            "Keep the summary under approximately 150 words. "
            "Avoid repetition and do not invent information."
        ),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = []

    for index, chunk in enumerate(chunks, start=1):
        cache_path = cache_dir / (
            f"map_{index:03d}_{get_hash(chunk)[:12]}.txt"
        )

        if cache_path.exists():
            print(
                f"Loading cached section "
                f"{index}/{len(chunks)}..."
            )
        else:
            print(
                f"Summarizing transcript section "
                f"{index}/{len(chunks)}..."
            )

        summary = cached_invoke(
            map_chain,
            chunk,
            cache_path
        )

        chunk_summaries.append(summary)

    # Step 2: Reduce partial summaries in smaller batches
    reduce_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert video summarizer. "
            "Combine these partial summaries into a shorter, "
            "coherent summary of approximately 150 words. "
            "Preserve the most important facts, names, events, "
            "causal relationships, and chronological order. "
            "Avoid repetition and do not invent information."
        ),
        ("human", "{text}")
    ])

    reduce_chain = (
        reduce_prompt
        | llm
        | StrOutputParser()
    )

    combined = "\n\n".join(chunk_summaries)
    level = 1

    while len(combined) > MAX_REDUCE_CHARS:
        if level > 8:
            raise RuntimeError(
                "Summary reduction exceeded 8 levels."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_REDUCE_CHARS,
            chunk_overlap=0
        )

        batches = splitter.split_text(combined)
        reduced_summaries = []

        print(
            f"Reducing summary level {level}: "
            f"{len(batches)} batches..."
        )

        for index, batch in enumerate(batches, start=1):
            print(
                f"Processing summary batch "
                f"{index}/{len(batches)}..."
            )

            cache_path = cache_dir / (
                f"reduce_{level}_{index:03d}_"
                f"{get_hash(batch)[:12]}.txt"
            )

            reduced = cached_invoke(
                reduce_chain,
                batch,
                cache_path
            )

            reduced_summaries.append(reduced)

        new_combined = "\n\n".join(reduced_summaries)

        if len(new_combined) >= len(combined):
            raise RuntimeError(
                "Summary reduction did not shorten the text."
            )

        combined = new_combined
        level += 1

    # Step 3: Generate final professional summary
    final_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert video summarizer. "
            "Combine the provided summaries into one "
            "professional summary using clear bullet points. "
            "Preserve important events, facts, and conclusions. "
            "Keep the chronological order when relevant. "
            "Avoid repetition and do not invent information."
        ),
        ("human", "{text}")
    ])

    final_chain = (
        final_prompt
        | llm
        | StrOutputParser()
    )

    print("Generating final summary...")

    final_summary = cached_invoke(
        final_chain,
        combined,
        final_cache
    )

    return final_summary


def generate_title(transcript: str) -> str:
    if not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    title_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Generate a professional, relevant title "
            "for this transcript or summary. "
            "Use a maximum of 8 words. "
            "Return only the title."
        ),
        ("human", "{text}")
    ])

    title_chain = (
        title_prompt
        | llm
        | StrOutputParser()
    )

    return invoke_with_retry(
        title_chain,
        {"text": transcript[:2000]}
    ).strip()
