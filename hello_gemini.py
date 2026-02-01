import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

def main():
    # Force global location as per requirements for Gemini 3
    location = "global" 
    project = os.getenv("GOOGLE_CLOUD_PROJECT")

    print(f"Using Project: {project}, Location: {location}")

    client = genai.Client(
        vertexai=True,
        project=project,
        location=location
    )

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview", 
            contents="Hello! Are you Gemini 3 Flash?",
            config=types.GenerateContentConfig(
                # thinking_config=types.ThinkingConfig(
                #     thinking_level=types.ThinkingLevel.LOW
                # )
            ),
        )
        print("\nResponse:")
        print(response.text)
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    main()
