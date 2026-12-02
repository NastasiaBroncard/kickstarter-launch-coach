# Kickstarter Launch Coach

An AI agent that gives Kickstarter creators feedback on their campaign **before launch**, while
they can still change their goal, length and pitch. Built for 15.071 The AI Edge (MIT Sloan, Fall 2026), Project 2.

**The problem.** Kickstarter is all-or-nothing: a campaign that reaches 85% of its goal gets $0.
In 2025, 410 campaigns raised 50–99% of their goal and still failed (Project 1).

**How it works.** The coach is an AI model with 3 tools. It decides itself when to use each one:

| Tool | What it does | Where it comes from |
|---|---|---|
| `score_draft` | Predicts the chance of funding, and re-scores "what-if" versions | Our Project 1 model (Model 4: gradient boosting + blurb embeddings) |
| `find_similar_campaigns` | Finds the most similar past campaigns (2019–2024) | Search over 146,036 campaigns: same subcategory, similar goal, closest blurb meaning |
| `check_goal` | Is the goal realistic? Recommends a range | Plain math on what the 30 most similar campaigns actually raised |

Flow: draft → score → similar campaigns → goal check → 2–3 fixes + rewritten blurb → re-score → report.
The creator then accepts or skips each suggested change and re-scores their own picks.
All numbers come from the tools; the AI only reasons and writes.

## Files
- `app.py`: the web page (Streamlit)
- `coach.py`: the tools, the agent loop, the prompts (`SYSTEM_PROMPT`) and the 2 benchmarks
- `run_examples.py`: evaluation on 8 real 2025 campaigns: coach vs. generic tips vs. plain AI
- `results.csv`, `results_reports.md`: evaluation outputs
- `EVALUATION.md`: results, failure modes and recommendations

## How to run
1. Create a `data/` folder with `model4.joblib`, `blurb_grader.joblib`, `slice_test.parquet` (Project 1)
   and `peer_meta.parquet`, `peer_emb.npy`, `retrieval_check_ids.csv` (similar-campaign index).
   These are too large for GitHub and are shared separately.
2. `python3 -m pip install -r requirements.txt`
3. Create `parley_settings.txt` with three lines (never upload it, it holds your key):
   ```
   PARLEY_API_KEY=your-key
   PARLEY_BASE_URL=https://parley.api.mit.edu/v1
   PARLEY_MODEL=claude-sonnet-5-5
   ```
4. `python3 -m streamlit run app.py`, or `python3 run_examples.py` for the evaluation.

Code written with help from Claude, in line with the course's AI policy.
