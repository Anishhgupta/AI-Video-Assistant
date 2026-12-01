
from dotenv import load_dotenv
import os

from utils.audio_processor import process_audio
from utils.transcript_cache import (
    load_cached_transcript,
    save_transcript
)

from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import (
    extract_action_item,
    extract_key_decison,
    extract_questions
)
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def run_pipeline(source: str, language: str = "english") -> dict:
    print("Starting AI video assistant")

    # Step 1: Check for cached transcript
    transcripts = load_cached_transcript(source, language)

    if transcripts is None:
        # Step 2: Process audio if cache is unavailable
        chunks = process_audio(source)

        # Step 3: Transcribe audio
        transcripts = transcribe_all(
            chunks,
            language=language
        )

        # Step 4: Save transcript for future use
        save_transcript(source, transcripts, language)

    print(
        f"Raw transcription (first 300 characters): "
        f"{transcripts[:300]}"
    )

   
    summary = summarize(transcripts)
    title = generate_title(summary)

   
    action_items = extract_action_item(transcripts)
    key_decisions = extract_key_decison(transcripts)
    questions = extract_questions(transcripts)

    
    rag_chain = build_rag_chain(transcripts,summary=summary)

    return {
        "title": title,
        "transcripts": transcripts,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": key_decisions,
        "questions": questions,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":
    source = input(
        "Enter the Youtube URL or local file path: "
    ).strip()

    language = input(
        "Enter the language of the video (default is english): "
    ).strip() or "english"

    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"Summary: {result['summary']}")
    print(f"Action Items: {result['action_items']}")
    print(f"Key Decisions: {result['key_decisions']}")
    print(f"Questions: {result['questions']}")
    print("=" * 60)
    print("AI video assistant finished")

    print("\nChat with AI assistant (type 'exit' to quit)")

    rag_chain = result["rag_chain"]

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        answer = ask_question(rag_chain, question)
        print(f"AI: {answer}")
