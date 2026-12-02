# Kickstarter Launch Coach: how it works, results and limitations

## How the agent works
- An AI (Claude Sonnet 5.5, via MIT's Parley API) gets a creator's draft campaign and 3 tools. It decides itself which tools to call and in what order:
  1. `score_draft`: Project 1 Model 4 predicts the chance of funding. It also re-scores "what-if" versions with the suggested changes.
  2. `find_similar_campaigns`: search over 146,036 campaigns from 2019–2024 (same subcategory, similar goal, closest blurb meaning).
  3. `check_goal`: plain Python math, so the AI can't invent numbers. It looks at what the 30 most similar campaigns actually raised. If fewer than half raised the draft's goal, it recommends a range that about half of them reached, never below the creator's minimum.
- It writes a report: verdict, funding goal advice, 2–3 fixes, a rewritten blurb, and the score before and after.
- **The creator stays in control:** in the app, they tick which suggested changes to accept and re-score their own picks.
- **Guardrails** (in `SYSTEM_PROMPT`, in `coach.py`): only use numbers from tools, cite real campaigns, never promise funding, warn when matches are loose, say "not enough info" instead of guessing.
- **Backup:** if the AI model can't call tools, the app falls back to a fixed order of steps and says so.

## Evaluation: 8 real 2025 campaigns, as they looked on launch day
Outputs are in `results.csv` (numbers) and `results_reports.md` (full text of each report for the coach and both benchmarks).
The campaigns were picked at random with a fixed seed before seeing any output: 5 near-misses, 2 funded, 1 far from its goal.

Benchmarks:
- **(a) Generic tips:** the same checklist for every creator, roughly today's process.
- **(b) Plain AI:** the same AI model with only the draft, and no model, data or tools.

| | Result |
|---|---|
| Agent completed with tools | 8 of 8 (4 tool calls each) |
| Speed / size | ~17 s and ~10,400 tokens per report (plain AI: ~11 s, ~1,400 tokens; generic tips: instant, free) |
| Goal advice on near-misses | Lowered the goal for 1 of 5 (Spider-Man LEGO: $2,700 → $600–1,100; it actually raised $1,851, so it would have been funded). Said "keep" for the other 4. |
| Score after fixes | Up for 2, flat for 2, down for 4 (2 of those by less than half a point, 2 by 10+ points). Every time the score dropped, the agent said so instead of hiding it. |
| What only the coach gives | A score, real comparable campaigns with what they raised, and a goal range based on data. By design, benchmarks (a) and (b) have no model or data, so they can't do any of this. Compare the full texts in `results_reports.md`. |

## Failure modes
1. **The Project 1 model is overconfident on 2025.** All 6 campaigns that failed scored 0.79–0.995 (4 of them above 0.93), and "Your Little Fairy Series" raised 2% of its goal but scored 0.99. The risk score barely separates good drafts from bad ones, so the goal check and the similar campaigns carry the advice.
2. **The goal check is too lenient.** It compares against similar campaigns in the same goal range, and most past campaigns got funded, so most goals look "normal". It recommended lowering only 1 of 5 near-misses.
3. **Fixes don't always help the score.** For HUGGE & HUE and Spider-Man, the suggested changes lowered the model score (0.79 → 0.69, 0.79 → 0.65). The agent reported this honestly but couldn't separate the effect of each change. The accept/skip step in the app now lets the creator test changes one by one.
4. **Blurb rewrites are cosmetic.** Almost every report rewrites the blurb, even for campaigns that were already funded.

## Recommendations
- Re-calibrate Model 4 on recent campaigns before showing its score to creators.
- Make the goal check stricter: compare with recent campaigns and use near-miss rates, not only funding rates.
- Have the agent test each fix separately, and only suggest the ones that help.
- Add Kickstarter's own guidance as a second knowledge source, so advice can cite it as well as past campaigns.

## Scope
Kept deliberately small, following the course guidance "less is more": 8 test campaigns instead of 40 and one simple app.
Code written with help from Claude, in line with the course's AI policy. The data files (models + similar-campaign index) are too large for GitHub and are shared separately.
