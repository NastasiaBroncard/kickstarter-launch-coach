# Kickstarter Launch Coach (15.071 Project 2)

An AI agent that gives Kickstarter creators feedback on their campaign **before launch**, while
they can still change their goal, length and pitch.

**The problem.** Kickstarter is all-or-nothing: a campaign that reaches 85% of its goal gets $0.
In 2025, 410 campaigns raised 50–99% of their goal and still failed (Project 1).

**How it works.** The coach is an AI model with 3 tools. It decides itself when to use each one:

| Tool | What it does | Where it comes from |
|---|---|---|
| `score_draft` | Predicts the chance of funding, and re-scores "what-if" versions | Our Project 1 model (Model 4: gradient boosting + blurb embeddings) |
| `find_similar_campaigns` | Finds the most similar past campaigns (2019–2024) | Search over 146,036 campaigns: same subcategory, similar goal, closest blurb meaning |
| `check_goal` | Is the goal realistic? Recommends a range | Plain math on what the 30 most similar campaigns actually raised |

Flow: draft → score → similar campaigns → goal check → 2–3 fixes + rewritten blurb → re-score → report.
All numbers come from the tools; the AI only reasons and writes.

## Files
- `app.py`: the web page (Streamlit)
- `coach.py`: the tools and the agent loop
- `run_examples.py`: evaluation on 8 real 2025 campaigns, coach vs. plain AI
- `data/`: model and data files (not on GitHub, too big; see below)

## How to run
1. Put these files in `data/`: `model4.joblib`, `blurb_grader.joblib`, `slice_test.parquet` (Project 1),
   and `peer_meta.parquet`, `peer_emb.npy`, `retrieval_check_ids.csv` (from `rag1_similar_campaigns.zip`).
2. `pip install -r requirements.txt`
3. Paste your Parley API key into `parley_settings.txt` (create it with PARLEY_API_KEY, PARLEY_BASE_URL=https://parley.api.mit.edu/v1, PARLEY_MODEL=claude-sonnet-5-5). Never upload it.
4. `streamlit run app.py`, or `python run_examples.py` for the evaluation.
