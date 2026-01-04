import anthropic
import time
import os
from pathlib import Path

def load_amazon_return_policy(file_path: str) -> str:
    """Load the article content from a file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def get_system_prompt(return_policy: str):
    return [
        {
            "type": "text", 
            "text": "You are an AI assistant tasked with analyzing the following text."
        },
        {
            "type": "text", 
            "text": f"<document>{return_policy}</document>",
            # Mark this block for caching
            "cache_control": {"type": "ephemeral"}
        }
    ]


file_path = Path(__file__).parent.parent.parent.parent / "data" / "amazon" / "amazon-return-policy.txt"
return_policy = load_amazon_return_policy(file_path)
system_prompt = get_system_prompt(return_policy)

client = anthropic.Anthropic()


def make_request(query: str):
    start_time = time.time()
    
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=100,
        system=system_prompt,
        messages=[
            {"role": "user", "content": query}
        ],
        # Beta header is required for caching features
        extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"}
    )
    
    end_time = time.time()
    
    print(f"\n--- New Request ---")
    print(f"Response: {response.content[0].text}")
    print(f"Latency: {end_time - start_time:.2f} seconds")
    print(f"Input Tokens (Normal): {response.usage.input_tokens}")
    print(f"Cache Creation Tokens: {response.usage.cache_creation_input_tokens}")
    print(f"Cache Read Tokens:     {response.usage.cache_read_input_tokens}")



def main():
    file_path = Path(__file__).parent.parent.parent.parent / "data" / "500-word-essay" / "elon.txt"
    return_policy = load_amazon_return_policy(file_path)

    # First Call: Creates the cache (Slower, full cost)
    make_request("Does it cost to return my items?")

    # Second Call: Hits the cache (Faster, 90% cheaper)
    make_request("Does it cost to return my items?")

    # New question
    make_request("How long does refund take from Amazon AU Gift Card to Gift Card Balance?")


if __name__ == "__main__":
    main()