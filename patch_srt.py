import os
import re
from typing import List
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

load_dotenv(override=True)

INPUT_FILE = "no_other_choice_eng.srt"
OUTPUT_FILE = "no_other_choice_zh.srt"
GAP_START = 1101
GAP_END = 1145
CONTEXT_SIZE = 10 # Increase context as requested

class SubtitleItem(BaseModel):
    index: int
    timestamp: str
    text: str

class TranslatedItem(BaseModel):
    index: int
    translation: str

class TranslationResult(BaseModel):
    items: List[TranslatedItem]

def parse_full_srt(filename):
    """Parses entire SRT file into a list of dicts."""
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    blocks = re.split(r'\n\s*\n', content.strip())
    parsed = []
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            try:
                idx = int(lines[0].strip())
                ts = lines[1].strip()
                txt = "\n".join(lines[2:])
                parsed.append({"index": idx, "timestamp": ts, "text": txt})
            except: continue
    return parsed

def main():
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    client = genai.Client(vertexai=True, project=project, location="global")

    english_items = parse_full_srt(INPUT_FILE)
    
    # Get the target items to translate
    target_items = [item for item in english_items if GAP_START <= item["index"] <= GAP_END]
    
    # Get context items (before the gap)
    context_cutoff = GAP_START - 1
    context_items = [item for item in english_items if (GAP_START - CONTEXT_SIZE) <= item["index"] < GAP_START]

    print(f"Patching indices {GAP_START} to {GAP_END} with {len(context_items)} context lines.")

    prompt = """
    You are an expert subtitle translator. 
    Translate the following English subtitles into Traditional Chinese (Taiwan).
    Maintain the nuance, tone, and context of the dialogue.
    
    The input includes 'Context Items' (previous lines for reference, do NOT translate) 
    and 'Items to Translate'. Timestamps are provided for timing context.
    
    Return ONLY the translations for the 'Items to Translate'.
    Output MUST be a JSON object containing an array 'items' where each element has 'index' and 'translation'.
    """

    context_data = [SubtitleItem(**item).model_dump() for item in context_items]
    target_data = [SubtitleItem(**item).model_dump() for item in target_items]
    
    full_content = f"CONTEXT ITEMS:\n{str(context_data)}\n\nITEMS TO TRANSLATE:\n{str(target_data)}"

    try:
        response = client.models.generate_content(
            model="gemini-3-pro-preview",
            contents=[prompt, full_content],
            config={
                "response_mime_type": "application/json",
                "response_schema": TranslationResult,
            },
        )
        
        result = TranslationResult.model_validate_json(response.text)
        translation_map = {item.index: item.translation for item in result.items}
        
        # Now read the existing output file and replace the range
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            zh_content = f.read()
        
        zh_blocks = re.split(r'\n\s*\n', zh_content.strip())
        new_zh_blocks = []
        
        for block in zh_blocks:
            lines = block.strip().split('\n')
            if not lines: continue
            try:
                idx = int(lines[0].strip())
                if GAP_START <= idx <= GAP_END:
                    # Replace with translation
                    ts = lines[1].strip()
                    trans = translation_map.get(idx, "[MISSING]")
                    new_zh_blocks.append(f"{idx}\n{ts}\n{trans}")
                else:
                    new_zh_blocks.append(block)
            except:
                new_zh_blocks.append(block)

        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            f.write("\n\n".join(new_zh_blocks) + "\n\n")
        
        print("Patch complete.")

    except Exception as e:
        print(f"Error during patch: {e}")

if __name__ == "__main__":
    main()
