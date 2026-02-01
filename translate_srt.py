import os
import re
from typing import List, Optional
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv(override=True)

INPUT_FILE = "no_other_choice_eng.srt"
OUTPUT_FILE = "no_other_choice_zh.srt"
CHUNK_SIZE = 999999
CONTEXT_SIZE = 3 # Number of previous lines to include as context
TIME_LIMIT_MINUTES = 10

class SubtitleItem(BaseModel):
    index: int
    text: str

class TranslatedItem(BaseModel):
    index: int
    translation: str

class TranslationResult(BaseModel):
    items: List[TranslatedItem]

def parse_srt(filename):
    """Parses SRT file and yields subtitle blocks."""
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()

    blocks = re.split(r'\n\s*\n', content.strip())
    
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            index = int(lines[0])
            timestamp_line = lines[1]
            text = "\n".join(lines[2:])
            
            start_time_str = timestamp_line.split('-->')[0].strip()
            h, m, s_ms = start_time_str.split(':')
            s, ms = s_ms.split(',')
            total_minutes = int(h) * 60 + int(m) + float(s)/60
            
            if total_minutes >= TIME_LIMIT_MINUTES:
                print(f"Reached {TIME_LIMIT_MINUTES} minute mark at index {index}. Stopping.")
                return 
            
            yield {
                "index": index,
                "timestamp": timestamp_line,
                "text": text
            }

def main():
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = "global"

    print(f"Using Project: {project}, Location: {location}")

    client = genai.Client(
        vertexai=True,
        project=project,
        location=location
    )

    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)
    
    chunk_buffer = []
    context_buffer = [] # Store previous items for context
    
    srt_iterator = parse_srt(INPUT_FILE)
    
    try:
        while True:
            try:
                item = next(srt_iterator)
                chunk_buffer.append(item)
                
                if len(chunk_buffer) >= CHUNK_SIZE:
                    process_chunk(client, chunk_buffer, context_buffer)
                    # Update context buffer with the last few items of the current chunk
                    context_buffer = chunk_buffer[-CONTEXT_SIZE:]
                    chunk_buffer = [] 
                    
            except StopIteration:
                if chunk_buffer:
                    process_chunk(client, chunk_buffer, context_buffer)
                break
    except Exception as e:
        print(f"An error occurred during processing: {e}")

def process_chunk(client, chunk: List[dict], context: List[dict]):
    """Sends a chunk to Gemini with context and writes the result."""
    
    subtitles_to_translate = [
        SubtitleItem(index=item["index"], text=item["text"]) 
        for item in chunk
    ]
    
    context_items = [
        SubtitleItem(index=item["index"], text=item["text"])
        for item in context
    ]
    
    print(f"Processing chunk: Indices {subtitles_to_translate[0].index} - {subtitles_to_translate[-1].index}")

    prompt = """
    You are an expert subtitle translator. 
    Translate the following English subtitles into Traditional Chinese (Taiwan).
    Maintain the nuance, tone, and context of the dialogue.
    
    I will provide a list of 'Context Items' (from previous lines, do NOT translate these) and 'Items to Translate'.
    Only output the translation for the 'Items to Translate'.
    Return the translations in the exact same order with corresponding indices.
    """
    
    # Construct content with explicit separation
    # We can pass a list of parts to contents.
    
    context_part = f"CONTEXT ITEMS (Reference Only):\n{str([item.model_dump() for item in context_items])}\n"
    target_part = f"ITEMS TO TRANSLATE:\n{str([item.model_dump() for item in subtitles_to_translate])}"
    
    full_content = context_part + "\n" + target_part if context else target_part

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=[prompt, full_content],
            config={
                "response_mime_type": "application/json",
                "response_schema": TranslationResult,
            },
        )
        
        try:
            result = TranslationResult.model_validate_json(response.text)
            
            translation_map = {item.index: item.translation for item in result.items}
            
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                for item in chunk:
                    idx = item["index"]
                    timestamp = item["timestamp"]
                    translated_text = translation_map.get(idx, item["text"])
                    
                    if idx not in translation_map:
                         print(f"Warning: Missing translation for index {idx}")

                    f.write(f"{idx}\n{timestamp}\n{translated_text}\n\n")
                    
        except Exception as e:
            print(f"Error parsing response for chunk {chunk[0]['index']}: {e}")
            print(f"Raw response: {response.text}")
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                 for item in chunk:
                    f.write(f"{item['index']}\n{item['timestamp']}\n[ERROR] {item['text']}\n\n")

    except Exception as e:
        print(f"API Error for chunk {chunk[0]['index']}: {e}")

if __name__ == "__main__":
    main()
