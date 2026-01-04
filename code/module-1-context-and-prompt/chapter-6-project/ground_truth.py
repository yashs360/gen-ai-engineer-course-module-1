import os
from typing import List
from pydantic import BaseModel, Field
from google import genai
import json
from chat_with_video import load_transcript

class EvalItem(BaseModel):
    id: int = Field(description="Unique incremental identifier for the question.")
    question: str = Field(description="Specific question derived from the transcript.")
    answer: str = Field(description="The ground truth answer based strictly on the transcript.")

class EvalDataset(BaseModel):
    items: List[EvalItem]


client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))


def generate_eval_dataset(transcript: str, num_questions: int = 5):
    prompt = f"""
    Act as an expert data annotator. Below is a transcript. 
    Create a gold-standard evaluation dataset consisting of {num_questions} 
    question and answer pairs. 
    
    Requirements:
    - Questions must be fact-based and answerable ONLY using the transcript.
    - Answers must be concise and accurate.
    - Assign a unique incrementing ID to each pair.

    Transcript:
    {transcript}
    """

    # Gemini 2.0 Flash is fast and good structured output
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": list[EvalItem], # Supports List of Schema now
        },
    )

    # Pydantic model
    return response.parsed


def write_ground_truth_to_file(dataset, filename):
    json_dataset = [item.model_dump() for item in dataset]
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(json_dataset, f, indent=2)
    print(f"Saved {len(json_dataset)} items to {filename}")

if __name__ == "__main__":
    # LnqKfLcszEg, kCc8FmEb1nY
    video_id = 'LnqKfLcszEg'
    transcript = load_transcript(f'./data-transcripts/transcript-{video_id}.txt')
    dataset = generate_eval_dataset(transcript, num_questions=100)
    write_ground_truth_to_file(dataset, f'./data-evals-ground-truth/{video_id}.json')
