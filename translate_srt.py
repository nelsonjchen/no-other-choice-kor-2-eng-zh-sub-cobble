import os
import re
import time
from typing import List, Optional
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv(override=True)

INPUT_FILE = "no_other_choice_eng.srt"
OUTPUT_FILE = "no_other_choice_zh.srt"
BIBLE_FILE = "movie_bible.md"
CHUNK_SIZE = 200 # Optimized for Flash and JSON limits
CONTEXT_SIZE = 10 
TIME_LIMIT_MINUTES = 999999

class SubtitleItem(BaseModel):
    index: int
    timestamp: str
    text: str

class TranslatedItem(BaseModel):
    index: int
    translation: str

class TranslationResult(BaseModel):
    items: List[TranslatedItem]

def parse_srt(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    blocks = re.split(r'\n\s*\n', content.strip())
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            try:
                idx = int(lines[0].strip())
                ts = lines[1].strip()
                txt = "\n".join(lines[2:])
                start_time_str = ts.split('-->')[0].strip()
                h, m, s_ms = start_time_str.split(':')
                s, ms = s_ms.split(',')
                total_minutes = int(h) * 60 + int(m) + float(s)/60
                if total_minutes >= TIME_LIMIT_MINUTES:
                    return 
                yield {"index": idx, "timestamp": ts, "text": txt}
            except: continue

def get_bible_content():
    if os.path.exists(BIBLE_FILE):
        with open(BIBLE_FILE, 'r', encoding='utf-8') as f:
            return f.read()
    return ""

def main():
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    client = genai.Client(vertexai=True, project=project, location="global")
    bible = get_bible_content()

    if os.path.exists(OUTPUT_FILE):
        os.remove(OUTPUT_FILE)
    
    chunk_buffer = []
    context_buffer = [] 
    srt_iterator = parse_srt(INPUT_FILE)
    
    try:
        while True:
            try:
                item = next(srt_iterator)
                chunk_buffer.append(item)
                if len(chunk_buffer) >= CHUNK_SIZE:
                    process_chunk(client, chunk_buffer, context_buffer, bible)
                    context_buffer = chunk_buffer[-CONTEXT_SIZE:]
                    chunk_buffer = [] 
            except StopIteration:
                if chunk_buffer:
                    process_chunk(client, chunk_buffer, context_buffer, bible)
                break
    except Exception as e:
        print(f"An error occurred: {e}")

def process_chunk(client, chunk: List[dict], context: List[dict], bible: str):
    subtitles_to_translate = [SubtitleItem(**item) for item in chunk]
    context_items = [SubtitleItem(**item) for item in context]
    
    print(f"Processing chunk: Indices {subtitles_to_translate[0].index} - {subtitles_to_translate[-1].index}")

    prompt = f"""
    You are an expert subtitle translator. 
    Translate the following English subtitles into Traditional Chinese (Taiwan).
    Maintain the nuance, tone, and character personality.
    
    MOVIE BIBLE (Use for terminology and context):
    {bible}
    
    Input includes 'Context Items' (previous lines for reference, do NOT translate) 
    and 'Items to Translate'. Timestamps provide timing context.
    
    Return ONLY JSON with 'index' and 'translation' for the 'Items to Translate'.
    """
    
    context_part = f"CONTEXT ITEMS:\n{str([item.model_dump() for item in context_items])}\n"
    target_part = f"ITEMS TO TRANSLATE:\n{str([item.model_dump() for item in subtitles_to_translate])}"
    full_content = context_part + "\n" + target_part if context else target_part

    start_time = time.time()
    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=[prompt, full_content],
            config={"response_mime_type": "application/json", "response_schema": TranslationResult},
        )
        duration = time.time() - start_time
        print(f"Took {duration:.2f}s")
        
        result = TranslationResult.model_validate_json(response.text)
        translation_map = {item.index: item.translation for item in result.items}
        
        with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
            for item in chunk:
                idx = item["index"]
                f.write(f"{idx}\n{item['timestamp']}\n{translation_map.get(idx, item['text'])}\n\n")
    except Exception as e:
        print(f"Error: {e}")
        with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
            for item in chunk: f.write(f"{item['index']}\n{item['timestamp']}\n[ERROR] {item['text']}\n\n")

if __name__ == "__main__":
    main()
