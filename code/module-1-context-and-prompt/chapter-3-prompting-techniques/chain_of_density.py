"""
This script implements the "Chain of Density" prompt technique which takes
a long article and progressively compresses it through multiple iterations,
each time adding more entities while maintaining the same compressed length.

Reference: https://arxiv.org/pdf/2309.04269
"From Sparse to Dense: GPT-4 Summarization with Chain of Density Prompting"
(Adams et al., 2023)
"""

import anthropic
import json
import os
import re
from pathlib import Path


api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise("Error: ANTHROPIC_API_KEY environment variable is not set.")

client = anthropic.Anthropic(api_key=api_key)


def load_article(file_path: str) -> str:
    """Load the article content from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def cod_prompt(article: str, num_iteration: int, max_words: int) -> str:
    return f"""
    Article:
    {article}

    You will generate increasingly concise, entity-dense summaries of the above article. 

    Repeat the following 2 steps {num_iteration} times. 

    Step 1. Identify 1-3 informative entities (";" delimited) from the Article which are missing from the previously generated summary. 
    Step 2. Write a new, denser summary of identical length which covers every entity and detail from the previous summary plus the Missing Entities. 

    A Missing Entity is:
    - Relevant: to the main story.
    - Specific: descriptive yet concise (5 words or fewer).
    - Novel: not in the previous summary.
    - Faithful: present in the Article. 
    - Anywhere: located anywhere in the Article. 

    Guidelines:
    - The first summary should be long (5-6 sentences, ~{max_words} words) yet highly non-specific, containing little information beyond the entities marked as missing. Use overly verbose language and fillers (e.g., "this article discusses") to reach ~{max_words} words.
    - Make every word count: rewrite the previous summary to improve flow and make space for additional entities.
    - Fusin: Make space for the new entities by fusing existing entities and snipping filler words. 
    - The summaries should become highly dense and concise yet self-contained, e.g., easily understood without the Article. 
    - Missing entities can appear anywhere in the new summary.
    - Never drop entities from the previous summary. If space cannot be made, add fewer new entities. 

    IMPORTANT: Return ONLY valid JSON without any markdown formatting, code blocks, or backticks.

    The JSON should be a list of dictionaries (length 5). 
    Each dictionary should contain:
    - "missing_entities": The list of new entities found.
    - "denser_summary": The new summary text.
    """


def chain_of_density(article: str, num_iterations: int = 5, max_words: int = 80) -> list[dict]:
    results = []
    previous_summary = None

    print(f"Starting Chain of Density compression with {num_iterations} iterations...\n")
    print("=" * 80)

    # Create the prompt
    prompt = cod_prompt(article, num_iterations, max_words)

    # Call the API
    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return message.content[0].text


def main():
    article_path = Path(__file__).parent.parent.parent.parent / "data" / "500-word-essay" / "elon.txt"
    article = load_article(article_path)
    print(f"Article loaded: {len(article.split())} words\n")

    # Apply Chain of Density
    results = chain_of_density(article)

    # Handle JSON issues, sometimes get wrapped in markdown format
    cleaned_json = re.sub(r'^```(?:json)?\s*|\s*```$', '', results.strip(), flags=re.MULTILINE)
    data = json.loads(cleaned_json)

    for i, item in enumerate(data, 1):
        print(f"--- Iteration {i} ---")
        print(f"Missing Entities: {item['missing_entities']}")
        print(f"Denser Summary: {item['denser_summary']}")
        print(f"Word length: {len(item['denser_summary'].split())}")
        print()


if __name__ == "__main__":
    main()
