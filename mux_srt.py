import re

ENG_FILE = "no_other_choice_eng.srt"
ZH_FILE = "no_other_choice_zh.srt"
MUX_FILE = "no_other_choice_mux.srt"

def parse_srt(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        content = f.read()
    blocks = re.split(r'\n\s*\n', content.strip())
    parsed = {}
    for block in blocks:
        lines = block.strip().split('\n')
        if len(lines) >= 3:
            try:
                idx = int(lines[0].strip())
                ts = lines[1].strip()
                txt = "\n".join(lines[2:])
                parsed[idx] = {"timestamp": ts, "text": txt}
            except: continue
    return parsed

def main():
    eng_data = parse_srt(ENG_FILE)
    zh_data = parse_srt(ZH_FILE)
    
    indices = sorted(set(eng_data.keys()) | set(zh_data.keys()))
    
    with open(MUX_FILE, 'w', encoding='utf-8') as f:
        for idx in indices:
            eng = eng_data.get(idx)
            zh = zh_data.get(idx)
            
            # Use timestamp from English as primary
            ts = eng["timestamp"] if eng else zh["timestamp"]
            
            zh_text = zh["text"] if zh else ""
            eng_text = eng["text"] if eng else ""
            
            # Combine: Chinese on top, English on bottom
            combined_text = f"{zh_text}\n{eng_text}".strip()
            
            f.write(f"{idx}\n{ts}\n{combined_text}\n\n")
            
    print(f"Muxing complete: {MUX_FILE}")

if __name__ == "__main__":
    main()
