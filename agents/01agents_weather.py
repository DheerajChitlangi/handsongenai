import json
import requests
import vertexai
from vertexai.generative_models import GenerativeModel, FunctionDeclaration, Tool
from dotenv import load_dotenv
import sys
import os

PROJECT_ID = "gen-ai-training-476514"  
LOCATION = "us-central1"  # e.g., "us-central1"

def main():
    load_dotenv()
    
    # Initialize Vertex AI
    vertexai.init(
        project=PROJECT_ID,
        location=LOCATION
    )
    
    # Define function declarations for Gemini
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
    
    get_latlong_func = FunctionDeclaration(
        name="get_latlong",
        description="Retrieve latitude and longitude information/data about a particular location/place",
        parameters={
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "the exact location whose latitude and longitude is to be determined",
                }
            },
            "required": ["location"]
        },
    )
    
    # Create a tool with both functions
    weather_tool = Tool(
        function_declarations=[get_weather_func, get_latlong_func],
    )
    
    # Initialize the Gemini model with function calling
    model = GenerativeModel(
        model_name="gemini-2.5-flash",
        tools=[weather_tool],
    )
    
    # Start a chat session
    chat = model.start_chat()
    
    # Send the initial message
    response = chat.send_message("How is the weather in Mumbai?")
    
    print("Initial Response:")
    print(response)
    
    # Check if the model wants to call a function
    if response.candidates[0].content.parts[0].function_call:
        function_call = response.candidates[0].content.parts[0].function_call
        function_name = function_call.name
        function_args = dict(function_call.args)
        
        print(f"\nFunction called: {function_name}")
        print(f"Arguments: {function_args}")
        
        location = function_args.get('location')
        if location:
            print(f"\nLocation: {location}")
            
            # Call the actual function
            function_result = getattr(sys.modules[__name__], function_name)(location)
            
            # Send the function response back to the model
            from vertexai.generative_models import Part
            function_response = Part.from_function_response(
                name=function_name,
                response={
                    "content": function_result,
                }
            )
            
            # Get the final response from the model
            final_response = chat.send_message(function_response)
            print("\nFinal Response:")
            print(final_response.text)
    else:
        # No function call, just print the text response
        print("\nResponse:")
        print(response.text)


def get_weather(location):
    """Fetch weather information for a given location"""
    print(f"\nGetting weather for: {location}")
    
    # Get coordinates from OpenWeatherMap Geocoding API
    geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={location}&limit=1&appid={os.getenv('OPENWEATHERMAP_API_KEY')}"
    
    try:
        geo_response = requests.get(geo_url, verify=False)
        geo_response.raise_for_status()
        geo_data = geo_response.json()
        
        if not geo_data:
            return f"Could not find location: {location}"
        
        latitude = geo_data[0]['lat']
        longitude = geo_data[0]['lon']
        
        # Get weather data
        weather_url = f"https://api.openweathermap.org/data/3.0/onecall?lat={latitude}&lon={longitude}&appid={os.getenv('OPENWEATHERMAP_API_KEY')}"
        weather_response = requests.get(weather_url, verify=False)
        weather_response.raise_for_status()
        weather_data = weather_response.json()
        
        # Format weather information
        weather_desc = weather_data['current']['weather'][0]['description']
        humidity = weather_data['current']['humidity']
        uv_index = weather_data['current']['uvi']
        
        weather_info = f"Weather: {weather_desc}\nHumidity: {humidity}%\nUV Index: {uv_index}"
        print(weather_info)
        
        return weather_info
        
    except Exception as e:
        error_msg = f"Error fetching weather: {str(e)}"
        print(error_msg)
        return error_msg


def get_latlong(location):
    """Fetch latitude and longitude for a given location"""
    print(f"\nGetting coordinates for: {location}")
    
    geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={location}&limit=1&appid={os.getenv('OPENWEATHERMAP_API_KEY')}"
    
    try:
        response = requests.get(geo_url, verify=False)
        response.raise_for_status()
        geo_data = response.json()
        
        if not geo_data:
            return f"Could not find location: {location}"
        
        latitude = geo_data[0]['lat']
        longitude = geo_data[0]['lon']
        
        coord_info = f"Latitude: {latitude}, Longitude: {longitude}"
        print(coord_info)
        
        return coord_info
        
    except Exception as e:
        error_msg = f"Error fetching coordinates: {str(e)}"
        print(error_msg)
        return error_msg


if __name__ == "__main__":
    main()