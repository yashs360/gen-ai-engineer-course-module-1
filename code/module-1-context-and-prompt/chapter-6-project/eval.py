import json
import os
from pathlib import Path
from typing import List
from collections import Counter
from statistics import mean
import hashlib

from pydantic import BaseModel, Field, ConfigDict
from openai import OpenAI

from chat_with_video import init_chat, send_message, load_transcript, Answer, MODEL_ID


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(strict=True)


class JudgeEvalResult(StrictBaseModel):
    accuracy_score: int = Field(..., ge=1, le=5)
    reasoning: str


client = OpenAI()

JUDGE_MODEL = "gpt-4o-mini"


def judge_answer(
    question: str,
    expected_answer: str,
    model_answer: str,
) -> JudgeEvalResult:
    prompt = f"""
    You are a strict evaluator.

    Question:
    {question}

    Expected Answer:
    {expected_answer}

    Model Answer:
    {model_answer}

    Score the model answer for factual accuracy ONLY.

    Scoring rules:
    - 5: Fully correct, matches expected meaning
    - 4: Mostly correct, minor omissions
    - 3: Partially correct
    - 2: Mostly incorrect
    - 1: Incorrect or hallucinated

    Return JSON with:
    - accuracy_score (1-5)
    """
    
    response = client.chat.completions.parse(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise evaluation engine."},
            {"role": "user", "content": prompt},
        ],
        response_format=JudgeEvalResult,
        temperature=0, # More deterministic and less creative for a judge
    )

    return response.choices[0].message.parsed


def compute_overall_metrics(results: List[dict]) -> dict:
    scores = [r["accuracy_score"] for r in results]

    return {
        "num_questions": len(scores),
        "average_accuracy": round(mean(scores), 3),
        "pass_rate": round(
            sum(1 for s in scores if s >= 4) / len(scores),
            3,
        ),
        "score_distribution": dict(Counter(scores)),
    }



def run_evals(
    transcript_path: str,
    evals_path: str,
    max_evals:int = 20
):
    transcript = load_transcript(transcript_path)
    chat_client = init_chat(transcript)

    evals = json.loads(Path(evals_path).read_text())
    results: List[dict] = []

    for item in evals[:max_evals]:
        print("-"*80)
        print(f"Evaluating Q{item['id']}")

        model_output: Answer = send_message(
            chat_client, item["question"]
        )

        eval_result = judge_answer(
            question=item["question"],
            expected_answer=item["answer"],
            model_answer=model_output.answer,
        )

        print(f"question: {item["question"]}")
        print(f"expected_answer: {item["answer"]}")
        print(f"model_answer: {model_output.answer}")
        print(f"accuracy_score: {eval_result.accuracy_score}")

        results.append({
            "id": item["id"],
            "question": item["question"],
            "expected_answer": item["answer"],
            "model_answer": model_output.answer,
            "accuracy_score": eval_result.accuracy_score,
            "reasoning": eval_result.reasoning,
        })

    return results


def write_eval_results(output_path, results):
    metrics = compute_overall_metrics(results)

    output = {
        "metrics": metrics,
        "results": results,
    }

    Path(output_path).write_text(json.dumps(output, indent=2))
    print("="*80)
    print(f"\nEval results: {output_path}")
    print(f"Average accuracy: {metrics['average_accuracy']}")
    print(f"Pass rate (≥4): {metrics['pass_rate']}")
    print("="*80)


if __name__ == "__main__":
    # LnqKfLcszEg, kCc8FmEb1nY
    video_id = 'LnqKfLcszEg'
    version_id = hashlib.md5(os.urandom(16)).hexdigest()[:5]

    
    results = run_evals(
        transcript_path=f"./data-transcripts/{video_id}.txt",
        evals_path=f"./data-evals-ground-truth/{video_id}.json",
        max_evals=20
    )

    print("="*80)
    print(f"LLM Model: {MODEL_ID}")
    print(f"LLM Judge: {JUDGE_MODEL}")
    print(f"Eval Run Version {version_id}")

    write_eval_results(
        f"./data-evals-results/{video_id}-version-{version_id}.json",
        results
    )
