with open(r'C:\Users\mahaj\.gemini\antigravity\brain\814ebe1f-939c-4551-b26c-3022f4225610\.system_generated\logs\transcript_full.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        if 'sess_7aeaa1c894c1451886fc' in line and '_events_by_session' in line:
            print(line[:500])
