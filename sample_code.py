import ollama

# Initialize the Ollama client (optional, if running on default host/port)
# client = ollama.Client(host='http://localhost:11434') # Uncomment if your Ollama server is on a different host/port

# Define the model to use
model_name = 'llama3' # Replace with the model you have downloaded

# Define the user message
user_message = 'Tell me a short story about a brave knight.'

# Invoke the model
response = ollama.chat(model=model_name, messages=[
    {'role': 'user', 'content': user_message},
])

# Print the model's response
print(response['message']['content'])