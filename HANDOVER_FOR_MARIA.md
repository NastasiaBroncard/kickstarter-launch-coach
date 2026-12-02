# Handover to Maria: Kickstarter Launch Coach (NB → MR)

## How the agent works
- An AI (Claude Sonnet 5.5, via MIT's Parley API) gets a creator's draft campaign and 3 tools. It decides itself which tools to call and in what order:
  1. `score_draft`: Project 1 Model 4 predicts the chance of funding. Also re-scores "what-if" versions with the suggested changes.
  2. `find_similar_campaigns`: Mary's search over 146,036 campaigns from 2019–2024 (same subcategory, similar goal, closest blurb meaning).
  3. `check_goal`: plain Python math, so the AI can't invent numbers. It looks at what the 30 most similar campaigns actually raised. If fewer than half raised the draft's goal, it recommends lowering the goal to a range about half of them reached, never below the creator's minimum.
- It writes a report: verdict, funding goal advice, 2–3 fixes, a rewritten blurb, and the score before and after.
- Guardrails are in the prompt: only use numbers from tools, cite real campaigns, never promise funding, warn when matches are loose.
- Demo app: `streamlit run app.py` (on a Mac: `python3 -m streamlit run app.py`). It has a "Load a random 2025 near-miss" button for the video.

## Evaluation: 8 real 2025 campaigns, as they looked on launch day
Files: `results.csv` (numbers) and `results_reports.md` (full text of every report, coach vs. plain AI).
Campaigns were picked at random with a fixed seed before seeing any output: 5 near-misses, 2 funded, 1 far from its goal.

| | Result |
|---|---|
| Agent completed with tools | 8 of 8 (4 tool calls each) |
| Speed / size | ~17 s and ~10,400 tokens per report (plain AI: ~11 s, ~1,400 tokens) |
| Goal advice on near-misses | Lowered the goal for 1 of 5 (Spider-Man LEGO: $2,700 → $600–1,100; it actually raised $1,851, so it would have been funded). Said "keep" for the other 4. |
| Score after fixes | Up for 2, flat for 2, down for 4 (2 of those by less than half a point, 2 by 10+ points). Every time the score dropped, the agent said so instead of hiding it. |

## Failure modes (good material for the slides)
1. **The Project 1 model is overconfident on 2025.** All 6 campaigns that failed scored 0.79–0.995 (4 of them above 0.93), and "Your Little Fairy Series" raised 2% of its goal but scored 0.99. So the risk score barely tells good drafts from bad ones; the goal check and the similar campaigns carry the advice.
2. **The goal check is too lenient.** It compares against similar campaigns in the same goal range, and ~73% of past campaigns got funded, so most goals look "normal". It recommended lowering only 1 of 5 near-misses.
3. **Fixes don't always help the score.** For HUGGE & HUE and Spider-Man, the suggested changes lowered the model score (0.79 → 0.69, 0.79 → 0.65). The agent said so and explained it couldn't separate the effects of each change. That's honest, but confusing for a creator.
4. **Blurb rewrites are cosmetic.** Almost every report rewrites the blurb, even for campaigns that were already funded.

## Ideas for recommendations
- Re-calibrate Model 4 on recent data before using its score with creators.
- Make the goal check stricter: compare with campaigns at the same goal *and* recent years, or use near-miss rates.
- Test each fix separately so creators can see which change helps.

## Note
The code was written with help from Claude, in line with the course's AI policy. Data files (models + Mary's index) aren't in this folder because they're too big: they're in our Drive (Project 1 folders + Mary's `rag1_similar_campaigns.zip`).
