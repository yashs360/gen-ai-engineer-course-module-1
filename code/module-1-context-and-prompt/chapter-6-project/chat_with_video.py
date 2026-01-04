from google import genai
from pydantic import BaseModel, Field, ConfigDict
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api .formatters import TextFormatter
from pathlib import Path
import os


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(
        strict=True,
    )

class Answer(StrictBaseModel):
    answer: str
    follow_up_questions: list[str]


client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

# gemini-2.0-flash-001 , gemini-2.0-flash-lite-001
MODEL_ID = "gemini-2.0-flash-lite-001"


def write_file(content, file_path):
    try:
        # Save to a file
        print(f"Saving transcript to: {file_path}")
        path = Path(file_path)
        if not path.exists():
            path.touch(exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
    except Exception as e:
        print(f"Error writing transcript: {e}")


def download_transcript(youtube_video_id):
    try:
        # Get transcript using the fetch method
        print(f"Fetching transcript for video id: {youtube_video_id}")
        transcript = YouTubeTranscriptApi().fetch(youtube_video_id)
        formatter = TextFormatter()
        return formatter.format_transcript(transcript.snippets)
    except Exception as e:
        print(f"Error fetching transcript: {e}")


def load_transcript(file_path: str) -> str:
    """Load the article content from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def send_message(chat_client, message):
    response = chat_client.send_message(message)
    output: Answer = response.parsed
    # Check token usage
    print(f"(Tokens used: {response.usage_metadata.total_token_count}, "
            f"Cached: {response.usage_metadata.cached_content_token_count})")
    return output


def init_chat(content):
    system_prompt="""
    You are an expert tutor and analyst.
    Answer the question and provide 2 follow up questions to continue the conversation. 
    Answer strictly based on the provided content. 
    Keep the conversation exciting and engaging.
    """

    # Create Cache. Gemini requires cache size > 2048 tokens
    print('Creating cache with Gemini')
    cache = client.caches.create(
        model=MODEL_ID,
        config=genai.types.CreateCachedContentConfig(
            contents=[content],
            system_instruction=system_prompt,
            ttl="3600s", # expire in 1 hour
        )
    )

    chat_client = client.chats.create(
        model=MODEL_ID,
        config=genai.types.GenerateContentConfig(
            cached_content=cache.name,
            response_mime_type="application/json",
            response_schema=Answer,
            temperature=0.7 # Lower for deteerministic
        )
    )

    print(f"Model Initialized: {MODEL_ID}")
    print(f"\nCache Created: {cache.name}")

    return chat_client


def chat_loop(chat_client):
    # Introduce the topic to user
    output: Answer = send_message(chat_client, "What is this tutorial about?")

    print("-" * 80)
    print(output.answer)
    print("\n\nAsk anything about this tutorial to learn more")
    print("Chat session started. Type 'exit' to quit.")
    
    # Q&A Loop
    while True:
        user_query = input("\nYou: ")
        if user_query.lower() in ['exit', 'quit']:
            break

        # The model uses the cached transcript + chat history for context
        output = send_message(chat_client, user_query)
        
        print("-" * 80)
        print(output.answer)
        print(f"\nFollow Up Questions:")
        print(f"{"\n".join(output.follow_up_questions)}")
        

def main():
    # https://www.youtube.com/watch?v=LnqKfLcszEg
    # https://www.youtube.com/watch?v=kCc8FmEb1nY
    youtube_link = input("Please Enter the YouTube Link: ")
    video_id = youtube_link.split('v=')[-1].split('&')[0].strip()

    file_path = f"./data-transcripts/{video_id}.txt"
    transcript = download_transcript(video_id)
    write_file(transcript, file_path)

    transcript = load_transcript(file_path)
    chat_client = init_chat(transcript)
    chat_loop(chat_client)


if __name__ == "__main__":
    main()