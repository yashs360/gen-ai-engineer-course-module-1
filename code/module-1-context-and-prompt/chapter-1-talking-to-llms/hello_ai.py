import anthropic
import os


def main():
    # Check for API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        return

    # Initialize the Anthropic client
    client = anthropic.Anthropic(api_key=api_key)
    user_input = input("Enter your question: ")

    # Make the API call
    message = client.messages.create(
        model="claude-sonnet-4-5",
        system="You are a comedian. You answer the question but with a pun or a joke.",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": user_input
            }
        ]
    )

    # Extract and print the response
    response_text = message.content[0].text

    print("=" * 80)
    print("Claude's Response:")
    print("=" * 80)
    print(response_text)
    print("=" * 80)

    # Some metadata
    print(f"\nModel used: {message.model}")
    print(f"Tokens used - Input: {message.usage.input_tokens}, Output: {message.usage.output_tokens}")
    print(f"Total tokens: {message.usage.input_tokens + message.usage.output_tokens}")


if __name__ == "__main__":
    main()
