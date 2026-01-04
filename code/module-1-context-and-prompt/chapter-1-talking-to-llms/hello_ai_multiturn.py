import anthropic
import os


def send_message(client, user_input, history, temperature=0.5):
    history.append({"role": "user", "content": user_input})

    # Send the full history to the API
    response = client.messages.create(
        model="claude-sonnet-4-5",
        temperature=temperature, # Higher value for more creative (0-1)
        system="You are a comedian. You answer the question but with a pun or a joke.",
        max_tokens=1024,
        messages=history
    )

    # Extract the assistant's response
    assistant_response = response.content[0].text
    
    # Append the assistant's response to the history for the next turn
    history.append({"role": "assistant", "content": assistant_response})

    print("=" * 80)
    print("Claude's Response:")
    print("=" * 80)
    print(assistant_response)
    print("=" * 80)

    # Some metadata
    print(f"\nModel used: {response.model}")
    print(f"Tokens used - Input: {response.usage.input_tokens}, Output: {response.usage.output_tokens}")
    print(f"Total tokens: {response.usage.input_tokens + response.usage.output_tokens}")

    return assistant_response


def main():
    # Check for API key
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        return

    # Initialize the Anthropic client
    client = anthropic.Anthropic(api_key=api_key)

    user_input_1 = input("Enter your question: ")
    conversation_history = [
        {"role": "user", "content": user_input_1}
    ]

    response_text = send_message(client, user_input_1, conversation_history)

    user_input_2 = input("Enter your question: ")
    response_text = send_message(client, user_input_2, conversation_history)


if __name__ == "__main__":
    main()
