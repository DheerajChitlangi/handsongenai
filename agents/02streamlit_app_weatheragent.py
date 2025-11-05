# agents/02streamlit_app_weatheragent.py it has state memory(streamlit.session_state) and responds to weather queries using function calling in Vertex AI Gemini.
# if you run this file, it will open a streamlit app where you can chat with the agent.
# Can also respond to generic queries.

import sys
import json
import os
import requests
from dotenv import load_dotenv
import streamlit as st
import vertexai
from vertexai.generative_models import GenerativeModel, FunctionDeclaration, Tool, Part

load_dotenv()

# Vertex AI Configuration
PROJECT_ID = "gen-ai-training-476514"
LOCATION = "us-central1"
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

st.title("Agent and Function Calling Demo - Vertex AI")

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'chat_session' not in st.session_state:
    st.session_state.chat_session = None

with st.sidebar:
    st.write("**Configuration**")
    st.write(f"Project: {PROJECT_ID}")
    st.write(f"Location: {LOCATION}")
    st.write(f"Model: gemini-2.5-flash")
    
    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.session_state.chat_session = None
        st.rerun()

def generate_response(input_text):
    """Generate response using Vertex AI Gemini with function calling"""
    
    # Initialize Vertex AI (only once)
    if st.session_state.chat_session is None:
        vertexai.init(project=PROJECT_ID, location=LOCATION)
        
        # Define function declaration for weather
        get_weather_func = FunctionDeclaration(
            name="get_weather",
            description="Retrieve real-time weather information/data about a particular location/place",
            parameters={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "the exact location whose real-time weather is to be determined",
                    }
                },
                "required": ["location"]
            },
        )
        
        # Create a tool with the function
        weather_tool = Tool(
            function_declarations=[get_weather_func],
        )
        
        # Initialize the Gemini model with function calling
        model = GenerativeModel(
            model_name="gemini-2.5-flash",
            tools=[weather_tool],
        )
        
        # Start a chat session (persistent)
        st.session_state.chat_session = model.start_chat()
    
    with st.spinner('Processing...'):
        has_function_call = False
        try:
            # Use the persistent chat session
            chat = st.session_state.chat_session
            
            # Send the message
            response = chat.send_message(input_text)
            
            # Check if the model wants to call a function
            has_function_call = False
            function_calls = []
            
            # Collect all function calls from the response
            if response.candidates and response.candidates[0].content.parts:
                for part in response.candidates[0].content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        has_function_call = True
                        function_calls.append(part.function_call)
            
            if has_function_call and function_calls:
                # Process all function calls
                function_responses = []
                
                for function_call in function_calls:
                    function_name = function_call.name
                    function_args = dict(function_call.args)
                    
                    location = function_args.get('location')
                    
                    if location:
                        # Call the actual function
                        weather_result = getattr(sys.modules[__name__], function_name)(location)
                        
                        # Create function response
                        function_responses.append(
                            Part.from_function_response(
                                name=function_name,
                                response={
                                    "content": weather_result,
                                }
                            )
                        )
                
                if function_responses:
                    # Send all function responses back to the model
                    final_response = chat.send_message(function_responses)
                    resp = final_response.text
                else:
                    resp = "Could not determine location from your query."
            else:
                # No function call, just use the text response
                resp = response.text
                
        except Exception as e:
            resp = f"Error: {str(e)}"
    
    # Add to chat history
    st.session_state.chat_history.append({
        "user": input_text,
        "assistant": resp,
        "function_called": function_calls[0].name if has_function_call and function_calls else None
    })
    
    # Display response
    st.success("**Response:**")
    st.info(resp)
    
    # Display model information
    with st.expander("Model Information"):
        st.write(f"**Model:** gemini-2.5-flash")
        st.write(f"**Project ID:** {PROJECT_ID}")
        st.write(f"**Location:** {LOCATION}")
        if has_function_call and function_calls:
            st.write(f"**Functions Called:** {len(function_calls)}")
            for i, fc in enumerate(function_calls):
                st.write(f"  {i+1}. {fc.name} - {dict(fc.args)}")
        else:
            st.write("**Function Called:** None (Direct response)")

def get_weather(location):
    """Fetch weather information for a given location"""
    print(f"get_weather function called. Parameter passed: {location}")
    
    try:
        # Get coordinates from OpenWeatherMap Geocoding API
        geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={location}&limit=1&appid={OPENWEATHERMAP_API_KEY}"
        geo_response = requests.get(geo_url)
        geo_response.raise_for_status()
        geo_data = geo_response.json()
        
        if not geo_data:
            return f"Could not find location: {location}"
        
        latitude = geo_data[0]['lat']
        longitude = geo_data[0]['lon']
        
        # Get weather data
        weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={latitude}&lon={longitude}&appid={OPENWEATHERMAP_API_KEY}&units=metric"
        weather_response = requests.get(weather_url)
        weather_response.raise_for_status()
        weather_data = weather_response.json()
        
        # Extract weather information
        description = weather_data['weather'][0]['description']
        temp = weather_data['main']['temp']
        humidity = weather_data['main']['humidity']
        
        # Return comprehensive weather info
        weather_info = f"{description.capitalize()}, Temperature: {temp}°C, Humidity: {humidity}%"
        return weather_info
        
    except Exception as e:
        error_msg = f"Error fetching weather: {str(e)}"
        print(error_msg)
        return error_msg

# Display chat history
if st.session_state.chat_history:
    st.subheader("Chat History")
    for i, exchange in enumerate(st.session_state.chat_history):
        with st.container():
            st.markdown(f"**🧑 User:** {exchange['user']}")
            st.markdown(f"**🤖 Assistant:** {exchange['assistant']}")
            if exchange['function_called']:
                st.caption(f"⚙️ Function called: {exchange['function_called']}")
            st.divider()

# Streamlit form
with st.form("my_form"):
    text = st.text_area(
        "Enter text:", 
        "What's the weather in Mumbai today?",
        height=100
    )
    submitted = st.form_submit_button("Submit")
    
    if submitted:
        if text.strip():
            generate_response(text)
        else:
            st.warning("Please enter a question!")