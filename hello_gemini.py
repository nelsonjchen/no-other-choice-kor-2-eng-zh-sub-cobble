# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "google-cloud-aiplatform",
#     "python-dotenv",
# ]
# ///

import os
import vertexai
from vertexai.preview.generative_models import GenerativeModel
from dotenv import load_dotenv

def main():
    load_dotenv()
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = "global" # Gemini 3 models require the global region

    if not project_id:
        print("Error: GOOGLE_CLOUD_PROJECT not set in .env")
        return

    print(f"Initializing Vertex AI with project: {project_id}")
    vertexai.init(project=project_id, location=location)

    # The model ID for Gemini 3 Pro in preview
    model_id = "gemini-3-pro-preview" 
    
    print(f"\nAttempting to load model: {model_id}")
    try:
        model = GenerativeModel(model_id)
        print("Generating haiku...")
        response = model.generate_content("Write a haiku about a brave AI pair programmer.")
        print("\nResponse:")
        print(response.text)
        print(f"\nSUCCESS with model: {model_id}")
    except Exception as e:
        print(f"Failed with {model_id}: {e}")

if __name__ == "__main__":
    main()
