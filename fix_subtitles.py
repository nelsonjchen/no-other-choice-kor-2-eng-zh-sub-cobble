import re
import difflib

def parse_srt(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by double newlines
    blocks = re.split(r'\n\n+', content.strip())
    entries = []
    
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            index = lines[0].strip()
            timestamp = lines[1].strip()
            text_lines = [l for l in lines[2:] if l.strip()]
            entries.append({
                'index': index,
                'timestamp': timestamp,
                'text_lines': text_lines,
                'raw_text': "\n".join(text_lines)
            })
    return entries

def contains_chinese(text):
    for char in text:
        if '\u4e00' <= char <= '\u9fff':
            return True
    return False

def separate_eng_zh(text_lines):
    eng_lines = []
    zh_lines = []
    for line in text_lines:
        if contains_chinese(line):
            zh_lines.append(line)
        else:
            eng_lines.append(line)
    return eng_lines, zh_lines

def normalize(text):
    # Remove all non-alphanumeric characters for comparison
    return re.sub(r'[^a-zA-Z0-9]', '', text).lower()

def main():
    orig_file = 'no_other_choice_eng.srt'
    gen_file = 'no_other_choice_eng_zh_refined.srt'
    output_file = 'no_other_choice_eng_zh.srt' # Overwrite the target
    
    print(f"Reading {orig_file}...")
    orig_entries = parse_srt(orig_file)
    print(f"Read {len(orig_entries)} original entries.")
    
    print(f"Reading {gen_file}...")
    gen_entries = parse_srt(gen_file)
    print(f"Read {len(gen_entries)} generated entries.")
    
    fixed_entries = []
    gen_idx = 0
    matches_found = 0
    
    print("Aligning...")
    
    for i, orig in enumerate(orig_entries):
        orig_text_lines = orig['text_lines']
        orig_norm = normalize("".join(orig_text_lines))
        
        # Heuristic: Scan ahead in generated entries
        # Search window: from gen_idx to gen_idx + 400 (broad search)
        # If we find a very strong match, take it.
        
        best_ratio = 0
        best_match_idx = -1
        
        search_limit = min(len(gen_entries), gen_idx + 400) # Look ahead 400 entries
        
        for j in range(gen_idx, search_limit):
            gen = gen_entries[j]
            gen_eng_lines, gen_zh_lines = separate_eng_zh(gen['text_lines'])
            gen_norm = normalize("".join(gen_eng_lines))
            
            # Optimization: skipping empty
            if not gen_norm: 
                continue

            # Quick check for exact match
            if orig_norm == gen_norm:
                best_ratio = 1.0
                best_match_idx = j
                break
            
            # Fuzzy match
            # Only do meaningful fuzzy match if strings have some length
            if len(orig_norm) > 5:
                matcher = difflib.SequenceMatcher(None, orig_norm, gen_norm)
                ratio = matcher.ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_match_idx = j
                    if ratio > 0.95: # Good enough to stop early
                        break
        
        # Decide if we found a match
        # Threshold: 0.8 seems reasonable
        threshold = 0.8
        
        if best_match_idx != -1 and best_ratio >= threshold:
            # Match found
            best_gen = gen_entries[best_match_idx]
            _, gen_zh = separate_eng_zh(best_gen['text_lines'])
            
            # If no Chinese found (failed separation?), try entire lines if no English found?
            if not gen_zh:
                pass
                
            new_text_lines = orig['text_lines'] + gen_zh
            matches_found += 1
            gen_idx = best_match_idx + 1 # Advance pointer
        else:
            # No match
            new_text_lines = orig['text_lines']
            # Don't advance gen_idx
            
        fixed_entries.append({
            'index': orig['index'],
            'timestamp': orig['timestamp'],
            'text_lines': new_text_lines
        })
        
        if i % 100 == 0:
            print(f"Processed {i}/{len(orig_entries)}... (Matches: {matches_found})")

    print(f"Alignment complete. Matches found: {matches_found}/{len(orig_entries)}")
    
    # Write output
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in fixed_entries:
            f.write(f"{entry['index']}\n")
            f.write(f"{entry['timestamp']}\n")
            for line in entry['text_lines']:
                f.write(f"{line}\n")
            f.write("\n")
            
    print(f"Saved fixed subtitles to {output_file}")

if __name__ == "__main__":
    main()
