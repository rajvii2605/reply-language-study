Code, prompts, model replies and per-prompt rating counts for "Which Language Should the Reply Be In?"
No names, timestamps or individual responses are included.
Prompts and checkers come from CS-IF (MIT licence): https://github.com/RamnathKumar181/CS-IF
Replies generated with Llama-3.1-8B-Instruct. Built with Llama.

Files
- prompts_60.csv: id, set (A/B), has_english_phrase_to_copy, prompt
- rating_counts.csv: id (last four digits), set, number of raters (113 for Set A, 104 for Set B) choosing English / Hindi / Hinglish / Any
- replies.csv: id, run (0-2), reply
- build.py: samples the prompts (seed 42)
- make_rating_forms.js: creates the two Google Forms
- run_study.py: generates replies and computes the main pass rates
The last two scripts contain local file paths that need editing before use.

- analysis_all.py: chance checks, thresholds, weighted score and bootstrap over all 217 responses. It needs the raw form exports, which are not shared.
- replies_qwen.csv: 180 replies from Qwen3-8B (4-bit, thinking off), same prompts and settings.
- second_model.py: compares the two models (needs run_study.py and the CS-IF repository).
- reproduce_from_counts.py: pass rates and random-answer baseline from the shared files.

## Reproducing
1. git clone https://github.com/RamnathKumar181/CS-IF and check out commit 17c3625, inside this folder.
2. pip install numpy pandas langdetect openai
3. python reproduce_from_counts.py and python second_model.py
Model replies were generated on a Kaggle T4 GPU; package versions at run time were not recorded.

## Data dictionary
- rating_counts.csv: id (CS-IF prompt), set (A or B), english, hindi, hinglish, any (number of form submissions choosing each).
- replies.csv, replies_qwen.csv: id (CS-IF prompt), run (0 to 2), reply (model output).
