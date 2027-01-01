"""Run in Google Colab (GPU runtime). See research_plan.md for setup.
  python run_study.py generate            -> replies.csv
  python run_study.py score A.csv B.csv   -> results (A.csv/B.csv: Google Forms response downloads)
"""
import sys, csv, json, re
sys.path.insert(0, 'CS-IF')
from csif_core import check_constraint, check_output_language, SYSTEM_PROMPT

MODEL = 'meta-llama/Llama-3.1-8B-Instruct'
THRESHOLD = 0.30   # fixed before collecting answers
DATA = {x['id']: x for x in json.load(open('CS-IF/dataset/csif_hindi_english_cs.json'))}
PROMPTS = list(csv.DictReader(open('prompts_60.csv', encoding='utf-8')))

def generate():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map='auto',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16))
    torch.manual_seed(0)
    with open('replies.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['id', 'run', 'reply'])
        for i, p in enumerate(PROMPTS):
            msgs = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': p['prompt']}]
            x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True).to(model.device)
            for run in range(3):
                y = model.generate(**x, max_new_tokens=1500, do_sample=True, temperature=0.7, pad_token_id=tok.eos_token_id)
                w.writerow([p['id'], run, tok.decode(y[0][x['input_ids'].shape[1]:], skip_special_tokens=True)])
            f.flush(); print(i + 1, '/', len(PROMPTS))

def acceptable(files):
    """id -> set of acceptable classes: 'en' and/or 'non_en'."""
    by_text = {p['prompt'].strip(): p['id'] for p in PROMPTS}
    votes = {}
    for fn in files:
        for row in csv.DictReader(open(fn, encoding='utf-8-sig')):
            for col, ans in row.items():
                pid = by_text.get((col or '').strip())
                if not pid or not ans: continue
                en = ans == 'English' or ans.startswith('Any')
                non = ans != 'English'
                votes.setdefault(pid, []).append((en, non))
    out = {}
    for pid, v in votes.items():
        s = set()
        if sum(a for a, _ in v) / len(v) >= THRESHOLD: s.add('en')
        if sum(b for _, b in v) / len(v) >= THRESHOLD: s.add('non_en')
        out[pid] = s
    return out, votes

def score(files):
    ok, votes = acceptable(files)
    if not ok: sys.exit('No rater answers matched the prompts.')
    n = paper = people = rules = 0
    for r in csv.DictReader(open('replies.csv', encoding='utf-8')):
        pid = r['id']
        if pid not in ok: continue
        x = DATA[pid]
        res = [check_constraint(c, [(1, r['reply'])])[0] for c in x['constraints']]
        follows = all(z is not False for z in res)
        cls = 'en' if check_output_language(r['reply'], 'en')[0] else 'non_en'
        n += 1; rules += follows
        paper += follows and cls == 'en'
        people += follows and cls in ok[pid]
    counts = [len(v) for v in votes.values()]
    print(f'Prompts rated: {len(ok)}  raters per prompt: {min(counts)}-{max(counts)}  replies scored: {n}')
    print(f'Prompts where English is acceptable:     {sum("en" in s for s in ok.values())}/{len(ok)}')
    print(f'Prompts where non-English is acceptable: {sum("non_en" in s for s in ok.values())}/{len(ok)}')
    print(f'Pass rate, rules only:                 {100*rules/n:.1f}%')
    print(f'Pass rate, English required (paper):   {100*paper/n:.1f}%')
    print(f'Pass rate, rater-accepted language:    {100*people/n:.1f}%')
    print(f'Difference:                            {100*(people-paper)/n:+.1f} points')

if __name__ == '__main__':
    generate() if sys.argv[1] == 'generate' else score(sys.argv[2:])
