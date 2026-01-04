import anthropic
from enum import Enum
import os


class LLMPersona(Enum):
    TERSE = "TERSE"
    HELPFUL = "HELPFUL"


def send_message(client, llm_persona, user_input):
    if llm_persona == LLMPersona.TERSE:
        system_prompt = """
        You are a senior software engineer.
        Answer concisely and to the point.
        Use technical language.
        No examples unless strictly necessary.
        """
        temperature = 0.1
    else:
        system_prompt = """
        You are a patient teacher explaining concepts to beginners.
        Use simple language.
        Include examples and analogies.
        Be encouraging.
        """
        temperature = 0.5

    # Send the full history to the API
    response = client.messages.create(
        model="claude-sonnet-4-5",
        temperature=temperature, # Higher value for more creative (0-1)
        system=system_prompt,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": user_input
            }
        ]
    )

    # Extract the assistant's response
    return response.content[0].text


def llm_judge(client, question, answer_a, answer_b):
    prompt = f"""
    You are an expert evaluator. You are given 1 question and 2 answers.
    Your task is to rate both answers from 1-5 on the following criteria:
    1. Clarity & Structure
    2. Brevity & Conciseness
    3. Factual Correctness
    4. Depth and Technical density
    5. Readability and Simplicity

    Use the following JSON format for your output:
    {{
      "metrics_answer_a": {{
        "clarity_structure": int,
        "brevity_conciseness": int,
        "factual_correctness": int,
        "depth_technical_density": int,
        "readability_simplicity": int
      }},
      "metrics_answer_b": {{
        "clarity_structure": int,
        "brevity_conciseness": int,
        "factual_correctness": int,
        "depth_technical_density": int,
        "readability_simplicity": int
      }}
    }}

    ---
    Question: {question}

    ---
    Answer A: {answer_a}

    ---
    Answer B: {answer_b}
    """


    # Send the full history to the API
    response = client.messages.create(
        model="claude-sonnet-4-5",
        temperature=0.0, # For deterministic results
        system="You are a precise JSON output generator for evaluation tasks.",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # Extract the assistant's response
    return response.content[0].text


def main():
    # Check for API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        return

    # Initialize the Anthropic client
    client = anthropic.Anthropic(api_key=api_key)

    questions = [
        "Explain how a hash map works",
        "What is overfitting in machine learning?",
        "How does TCP differ from UDP?",
        "What is a database index?"
    ]
    for query in questions:
        print("=" * 80)
        response_persona_terse = send_message(client, LLMPersona.TERSE, query)
        response_persona_helpful = send_message(client, LLMPersona.HELPFUL, query)
        print(f"TERSE: {response_persona_terse}")
        print("-" * 80)
        print(f"HELPFUL: {response_persona_helpful}")
        print("-" * 80)
        print(llm_judge(client, query, response_persona_terse, response_persona_helpful))
        

if __name__ == "__main__":
    main()
