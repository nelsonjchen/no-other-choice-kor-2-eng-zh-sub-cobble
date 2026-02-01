import re
import math

INPUT_FILE = "no_other_choice_eng.srt"

def parse_srt(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    blocks = re.split(r'\n\s*\n', content.strip())
    parsed = []
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            parsed.append("\n".join(lines[2:]))
    return parsed

def main():
    dialogues = parse_srt(INPUT_FILE)
    total_blocks = len(dialogues)
    
    # Calculate stats
    total_chars = sum(len(d) for d in dialogues)
    total_words = sum(len(d.split()) for d in dialogues)
    avg_words = total_words / total_blocks
    avg_chars = total_chars / total_blocks
    
    # Token estimation (rough)
    # 1 word ~ 1.3 tokens
    # Formatting (indices, brackets, json overhead) adds tokens
    est_tokens_per_block = (avg_words * 1.3) + 20 
    
    # Gemini 3 Pro/Flash Preview Output Limit is typically around 8192 tokens.
    # We want to stay well within that to avoid truncation.
    target_output_limit = 6000 # Conservative target
    
    rec_chunk_size = math.floor(target_output_limit / est_tokens_per_block)
    
    # Context recommendation
    # If lines are short, we need more lines to get the full meaning of a scene.
    # Typically 10-15 lines covers a decent conversational turn.
    rec_context = 15 if avg_words < 5 else 10
    
    print(f"SRT Analysis for: {INPUT_FILE}")
    print(f"--------------------------------")
    print(f"Total Subtitle Blocks: {total_blocks}")
    print(f"Average Words/Block:   {avg_words:.2f}")
    print(f"Average Chars/Block:   {avg_chars:.2f}")
    print(f"Est. Tokens/Block:     {est_tokens_per_block:.1f}")
    print(f"\nRecommendations:")
    print(f"--------------------------------")
    print(f"Recommended Chunk Size:   {min(rec_chunk_size, 500)} (To stay safe with JSON output limits)")
    print(f"Recommended Context Size: {rec_context} (To maintain dialogue flow)")
    print(f"Total API Calls Required: {math.ceil(total_blocks / min(rec_chunk_size, 500))}")

if __name__ == "__main__":
    main()
