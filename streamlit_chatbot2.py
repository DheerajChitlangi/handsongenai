import streamlit as st
import vertexai
from vertexai.generative_models import GenerativeModel, Content, Part, Role

# --- Configuration ---
# NOTE: Replace these with your actual GCP Project ID and Location.
# I'm using the values provided in your original script.
PROJECT_ID = "gen-ai-training-476514"
LOCATION = "us-central1"
SYSTEM_PROMPT = "You are a helpful assistant"
MODEL_NAME = "gemini-2.5-flash"

st.set_page_config(
    page_title="🇫🇷 Gemini Travel Assistant Chat",
    layout="centered"
)
st.title("Chatbot Assistant")
st.caption(f"Google Gemini ({MODEL_NAME})streamlit run Streamlit")

# --- Step 1: Initialize Vertex AI Client and Chat Session ---

@st.cache_resource
def get_chat_session():
    """
    Initializes Vertex AI and creates a persistent ChatSession.
    This function is cached to prevent re-initializing on every Streamlit rerun.
    """
    try:
        # Initialize Vertex AI client
        vertexai.init(project=PROJECT_ID, location=LOCATION)

        # Load the generative model with the system instruction
        model = GenerativeModel(
            MODEL_NAME,
            system_instruction=SYSTEM_PROMPT
        )

        # Start a chat session to maintain conversation history
        chat = model.start_chat()
        return chat

    except Exception as e:
        st.error(f"Error initializing Vertex AI. Please check your Project ID, Location, and ensure the Vertex AI API is enabled. Error: {e}")
        st.stop()
        return None # Should not be reached due to st.stop()

# Get the cached chat session
chat_session = get_chat_session()

# --- Step 2: Initialize Chat History in Session State ---

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "text": "Bonjour ! Je suis votre assistant de voyage. Comment puis-je vous aider à planifier votre prochain voyage ?"}
    ]

# --- Step 3: Display Chat History ---

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])

# --- Step 4: Handle User Input and Model Response ---

if user_prompt := st.chat_input("Posez votre question (e.g., 'Que visiter à Paris ?')"):
    # 1. Display user message
    st.session_state.messages.append({"role": "user", "text": user_prompt})
    with st.chat_message("user"):
        st.write(user_prompt)

    # 2. Get model response
    try:
        # Send message to the Gemini chat session
        response = chat_session.send_message(user_prompt)
        ai_response_text = response.text

        # 3. Display assistant message and update history
        with st.chat_message("assistant"):
            st.write(ai_response_text)
        
        st.session_state.messages.append({"role": "assistant", "text": ai_response_text})

    except Exception as e:
        error_message = f"Désolé, une erreur s'est produite lors de la génération de la réponse. ({e})"
        with st.chat_message("assistant"):
            st.error(error_message)
        st.session_state.messages.append({"role": "assistant", "text": error_message})


# Optional: Add a button to clear the chat history
if st.button("Effacer l'historique de chat"):
    st.session_state.messages = [
        {"role": "assistant", "text": "Bonjour ! Je suis votre assistant de voyage. Comment puis-je vous aider à planifier votre prochain voyage ?"}
    ]
    st.rerun()

# Note on System Prompt: The model is instructed to always respond in French,
# even if the user prompts in another language, testing the system instruction's enforcement.
