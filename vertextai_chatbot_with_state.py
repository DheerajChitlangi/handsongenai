import os
import streamlit as st
import vertexai
from vertexai.generative_models import GenerativeModel
from dotenv import load_dotenv

# --- Configuration ---
class Config:
    PROJECT_ID = "gen-ai-training-476514"
    LOCATION = "us-central1"
    MODEL_NAME = "gemini-2.5-flash"
    DEFAULT_SYSTEM_PROMPT = "You are a helpful travel assistant"

# --- Vertex AI Manager ---
class VertexAIManager:
    def __init__(self, project_id: str, location: str):
        self.project_id = project_id
        self.location = location
        self.model = None
        self.chat_session = None  # Store chat session for conversation history
        
    def initialize(self):
        """Initialize Vertex AI with project details"""
        try:
            vertexai.init(project=self.project_id, location=self.location)
            return True, "Vertex AI initialized successfully"
        except Exception as e:
            return False, f"Error initializing Vertex AI: {e}"
    
    def load_model(self, model_name: str, system_instruction: str):
        """Load the generative model with system instruction"""
        try:
            self.model = GenerativeModel(
                model_name,
                system_instruction=system_instruction
            )
            # Start a new chat session - this remembers conversation history
            self.chat_session = self.model.start_chat()
            return True, "Model loaded successfully"
        except Exception as e:
            return False, f"Error loading model: {e}"
    
    def generate_response(self, prompt: str) -> tuple[bool, str]:
        """Generate response from the model"""
        if not self.chat_session:
            return False, "Chat session not started"
        
        try:
            # Use chat_session instead of model - it remembers previous messages
            response = self.chat_session.send_message(prompt)
            return True, response.text
        except Exception as e:
            return False, f"Error generating response: {e}"

# --- Streamlit UI ---
def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'ai_manager' not in st.session_state:
        st.session_state.ai_manager = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False

def initialize_vertex_ai(system_prompt: str):
    """Initialize Vertex AI and load model"""
    if not st.session_state.initialized:
        ai_manager = VertexAIManager(Config.PROJECT_ID, Config.LOCATION)
        
        # Initialize Vertex AI
        success, message = ai_manager.initialize()
        if not success:
            st.error(message)
            return False
        
        # Load model
        success, message = ai_manager.load_model(Config.MODEL_NAME, system_prompt)
        if not success:
            st.error(message)
            return False
        
        st.session_state.ai_manager = ai_manager
        st.session_state.initialized = True
        st.success("✅ Chatbot initialized successfully!")
    
    return True

def main():
    st.set_page_config(
        page_title="Vertex AI Chatbot",
        page_icon="🤖",
        layout="wide"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        system_prompt = st.text_area(
            "System Prompt",
            value=Config.DEFAULT_SYSTEM_PROMPT,
            height=100,
            help="Define the chatbot's behavior and personality"
        )
        
        st.divider()
        
        st.info(f"**Project ID:** {Config.PROJECT_ID}\n\n**Location:** {Config.LOCATION}\n\n**Model:** {Config.MODEL_NAME}")
        
        if st.button("🔄 Reset Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.initialized = False
            st.session_state.ai_manager = None
            st.rerun()
    
    # Main chat interface
    st.title("🤖 Vertex AI Chatbot")
    st.caption("Powered by Google Gemini")
    
    # Initialize Vertex AI with current system prompt
    if not initialize_vertex_ai(system_prompt):
        st.stop()
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                success, response = st.session_state.ai_manager.generate_response(prompt)
                
                if success:
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    st.error(f"❌ {response}")

if __name__ == "__main__":
    # Optionally load environment variables
    # load_dotenv()
    main()