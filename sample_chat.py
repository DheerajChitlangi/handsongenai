import ollama

def chat_with_ollama(model_name="llama3"):
    """
    Initiates a simple command-line chat application with an Ollama model.
    """
    print(f"Starting chat with {model_name}. Type 'exit' to quit.")
    messages = []

    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            break

        messages.append({'role': 'user', 'content': user_input})

        try:
            # Stream the response for a more interactive experience
            stream = ollama.chat(model=model_name, messages=messages, stream=True)
            assistant_response_content = ""
            print("Assistant: ", end="")
            for chunk in stream:
                content = chunk['message']['content']
                assistant_response_content += content
                print(content, end="", flush=True)
            print() # Newline after the full response

            messages.append({'role': 'assistant', 'content': assistant_response_content})

        except ollama.ResponseError as e:
            print(f"Error communicating with Ollama: {e}")
            messages.pop() # Remove the user's message if an error occurred

if __name__ == "__main__":
    # You can change 'llama2' to any other model you have pulled in Ollama
    chat_with_ollama(model_name="llama3")