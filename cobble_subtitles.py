import os
import re
import time
import vertexai
from vertexai.preview.generative_models import GenerativeModel
from dotenv import load_dotenv

def parse_srt_blocks(content):
    """Parses SRT content into a list of raw subtitle blocks."""
    # Split by double newlines, but handle potential variations
    blocks = re.split(r'\n\n+', content.strip())
    # Filter out empty blocks
    return [b for b in blocks if b.strip()]

def parse_srt_entries(content):
    """Parses SRT content into a list of (index, timestamp, text) tuples."""
    pattern = re.compile(r'(\d+)\n(\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3})\n((?:(?!\n\n).)*)', re.DOTALL)
    # Re-normalize newlines for regex stability
    normalized_content = content.replace('\r\n', '\n')
    return pattern.findall(normalized_content)

def main():
    load_dotenv()
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
    location = "global"

    if not project_id:
        print("Error: GOOGLE_CLOUD_PROJECT not set in .env")
        return

    print(f"Initializing Vertex AI with project: {project_id}")
    vertexai.init(project=project_id, location=location)

    input_filename = "no_other_choice_eng.srt"
    output_filename = "no_other_choice_eng_zh.srt"

    try:
        with open(input_filename, "r", encoding="utf-8") as f:
            input_content = f.read()
    except FileNotFoundError:
        print(f"Error: {input_filename} not found.")
        return

    model_id = "gemini-3-flash-preview"
    # model_id = "gemini-3-pro-preview" 
    print(f"Loading model: {model_id}")
    model = GenerativeModel(model_id)

    # Parse into blocks
    blocks = parse_srt_blocks(input_content)
    total_blocks = len(blocks)
    print(f"Parsed {total_blocks} subtitle blocks.")

    # Chunking
    CHUNK_SIZE = 150 # Number of subtitles per request
    chunks = [blocks[i:i + CHUNK_SIZE] for i in range(0, total_blocks, CHUNK_SIZE)]
    print(f"Processing in {len(chunks)} chunks...")

    generated_full_content = ""
    
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}...")
        chunk_text = "\n\n".join(chunk)
        
        prompt = f"""
        You are a professional subtitle translator.
        Your task is to translate the following English subtitles into Chinese.
        The output must contain BOTH the original English line and the translated Chinese line below it for each subtitle entry.
        
        IMPORTANT REQUIREMENTS:
        1. Maintain the EXACT SAME subtitle index numbers and timestamps as the input.
        2. The format for each entry must be:
           [Index]
           [Timestamp]
           [English Text]
           [Chinese Text]
           
        3. Do NOT merge or split subtitles. Keep the one-to-one mapping.
        4. Output ONLY the SRT content. Do not include markdown code blocks or explanations.
        
        Here is the SRT content to process:
        
        {chunk_text}
        """
        
        retries = 3
        for attempt in range(retries):
            try:
                response = model.generate_content(prompt)
                chunk_output = response.text
                
                # Cleanup
                chunk_output = re.sub(r'^```srt\s*', '', chunk_output)
                chunk_output = re.sub(r'^```\s*', '', chunk_output)
                chunk_output = re.sub(r'\s*```$', '', chunk_output)
                
                generated_full_content += chunk_output.strip() + "\n\n"
                break
            except Exception as e:
                print(f"Error processing chunk {i+1} (Attempt {attempt+1}/{retries}): {e}")
                time.sleep(2)
    chunked_filename = "no_other_choice_eng_zh_chunked.srt"
    with open(chunked_filename, "w", encoding="utf-8") as f:
        f.write(generated_full_content)
    print(f"Chunked generation complete. Saved to {chunked_filename}")

    # Validate Chunked Output
    print("\nValidating chunked output...")
    global validate_srt # Make sure we can access the validation logic? 
    # Better to just extract validation into a function used by both.
    
    is_chunked_valid = validate_srt_file(input_content, generated_full_content)
    
    final_content = generated_full_content
    final_source = "chunked"

    if is_chunked_valid:
        print("Chunked output is VALID. Proceeding to refinement...")
        
        # --- Refinement Pass with Gemini 3 Pro ---
        print("\nStarting refinement pass with Gemini 3 Pro for consistency and alignment...")
        
        refinement_model_id = "gemini-3-pro-preview"
        print(f"Loading refinement model: {refinement_model_id}")
        refinement_model = GenerativeModel(refinement_model_id)

        refinement_prompt = f"""
        You are a professional expert subtitle editor.
        I have a subtitle file where English subtitles were translated to Chinese in chunks.
        Because it was processed in chunks, there might be inconsistencies in tone, style, or specific terms across the file.
        
        Your task is to:
        1. Review the entire subtitle file below.
        2. Fix any inconsistent terms, tone, or awkward phrasing in the Chinese translations to make it flow naturally and consistently.
        3. ensure the alignment of English and Chinese text is correct.
        4. Maintain the EXACT SAME subtitle index numbers and timestamps as the input.
        
        The format for each entry must be:
        [Index]
        [Timestamp]
        [English Text]
        [Chinese Text]

        Output the FULL, corrected SRT file. Do not summarize.
        
        Here is the content to refine:
        
        {generated_full_content}
        """

        try:
            print("Sending full content for refinement... (this main take a while)")
            response_refine = refinement_model.generate_content(refinement_prompt)
            refined_content = response_refine.text
            
            # Cleanup
            refined_content = re.sub(r'^```srt\s*', '', refined_content)
            refined_content = re.sub(r'^```\s*', '', refined_content)
            refined_content = re.sub(r'\s*```$', '', refined_content)
            
            refined_filename = "no_other_choice_eng_zh_refined.srt"
            with open(refined_filename, "w", encoding="utf-8") as f:
                f.write(refined_content)
            print(f"Refined subtitles saved to {refined_filename}")
            
            # Validate Refined Output
            print("\nValidating refined output...")
            is_refined_valid = validate_srt_file(input_content, refined_content)
            
            if is_refined_valid:
                print("Refined output is VALID. Using refined version.")
                final_content = refined_content
                final_source = "refined"
            else:
                print("Refined output FAILED validation. Reverting to chunked version.")
                
        except Exception as e:
            print(f"Error during refinement pass: {e}")
            print("Skipping refinement and using chunked output.")
    else:
        print("Chunked output FAILED validation. Skipping refinement to avoid compounding errors.")

    # Write to final file
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(final_content)
    print(f"\nFinal output ({final_source}) saved to {output_filename}")


def validate_srt_file(original_content, generated_content):
    original_subs = parse_srt_entries(original_content)
    generated_subs = parse_srt_entries(generated_content)
    
    if not generated_subs:
        print("Error: Could not parse generated subtitles.")
        return False

    is_valid = True
    
    if len(original_subs) != len(generated_subs):
        print(f"Warning: count mismatch. Original: {len(original_subs)}, Generated: {len(generated_subs)}")
        is_valid = False
    
    mismatch_limit = 5
    mismatch_count = 0
    
    for i, (orig_idx, orig_ts, orig_text) in enumerate(original_subs):
        if i >= len(generated_subs):
            break
            
        gen_idx, gen_ts, gen_text = generated_subs[i]
        
        current_mismatch = False
        if orig_idx != gen_idx:
            print(f"Mismatch at index {i}: Index {orig_idx} vs {gen_idx}")
            current_mismatch = True
            
        if orig_ts.strip() != gen_ts.strip():
            print(f"Mismatch at index {orig_idx}: Timestamp '{orig_ts}' vs '{gen_ts}'")
            current_mismatch = True
            
        if current_mismatch:
            is_valid = False
            mismatch_count += 1
            if mismatch_count >= mismatch_limit:
                print("Too many mismatches, stopping detailed validation.")
                break
                
    if is_valid:
        print("Validation SUCCESS.")
        return True
    else:
        print("Validation FAILED.")
        return False

if __name__ == "__main__":
    main()
