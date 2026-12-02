"""
run_examples.py - the evaluation. Runs the coach and 2 benchmarks on 8 real 2025 campaigns
(as they looked on launch day): (a) generic tips, the same text for everyone, and
(b) a plain AI with no model, no data and no tools.

Run it with:   python run_examples.py
Takes about 5-10 minutes. Creates results.csv (numbers) and results_reports.md (full text).
"""
import pandas as pd
import coach

# 8 real 2025 campaigns: 5 near-misses, 2 successes, 1 far from its goal.
# Picked at random with a fixed seed BEFORE looking at any results (so we can't cherry-pick).
test = pd.read_parquet(coach.DATA / "slice_test.parquet")
test = test[test["blurb"].fillna("").str.len() > 20]
try:  # Mary used these 10 to check her search; leave them out
    used = pd.read_csv(coach.DATA / "retrieval_check_ids.csv")["id"]
    test = test[~test["id"].isin(used)]
except FileNotFoundError:
    pass

far = test[(test["success"] == 0) & (test["near_miss"] == 0)]
picked = pd.concat([test[test["near_miss"] == 1].sample(5, random_state=2026),
                    test[test["success"] == 1].sample(2, random_state=2026),
                    far.sample(1, random_state=2026)])

rows, texts = [], []
for i, (_, c) in enumerate(picked.iterrows(), 1):
    outcome = "near-miss" if c["near_miss"] == 1 else ("funded" if c["success"] == 1 else "far from goal")
    print(f"[{i}/8] {c['name'][:60]}  ({outcome})")
    draft = coach.draft_from_row(c)
    agent = coach.run_coach(draft)
    plain = coach.run_plain_ai(draft)
    rng = agent["recommended_range_usd"]
    rows.append({
        "id": c["id"], "name": c["name"], "actual_outcome": outcome,
        "goal_usd": round(c["goal_usd"]), "amount_raised_usd": round(c["post_usd_pledged"]),
        "pct_of_goal_raised": round(c["post_pct_funded"]),
        "original_score": agent["original_score"], "new_score": agent["new_score"],
        "changes_tested": agent["changes_tested"],
        "goal_recommendation": agent["goal_recommendation"],
        "recommended_goal_low": rng[0] if rng else None,
        "recommended_goal_high": rng[1] if rng else None,
        # Would the recommended goal have been reached? (upper bound: a lower goal can change backer behavior)
        "would_have_been_funded_at_recommended_goal": (c["post_usd_pledged"] >= rng[0]) if rng else None,
        "confidence": agent["confidence"], "mode": agent["mode"],
        "agent_tool_calls": len(agent["trace"]), "agent_seconds": agent["seconds"],
        "agent_tokens": agent["tokens"], "plain_seconds": plain["seconds"],
        "plain_tokens": plain["tokens"],
    })
    texts.append(f"# {i}. {c['name']}\n\n**Actual outcome:** {outcome}, raised "
                 f"${c['post_usd_pledged']:,.0f} of ${c['goal_usd']:,.0f}\n\n"
                 f"**Blurb:** {c['blurb']}\n\n## Coach (agent)\n\n{agent['report']}\n\n"
                 f"## Plain AI (no tools)\n\n{plain['report']}\n\n---\n")

pd.DataFrame(rows).to_csv("results.csv", index=False)
header = ("# Benchmark (a): generic tips\n\nEvery campaign below gets exactly this text "
          "(no AI, no data), which is roughly what creators get today:\n\n"
          + coach.GENERIC_TIPS + "\n\n---\n\n")
open("results_reports.md", "w").write(header + "\n".join(texts))
print("\nSaved results.csv and results_reports.md")
print(pd.DataFrame(rows)[["name", "actual_outcome", "original_score", "new_score",
                          "goal_recommendation", "would_have_been_funded_at_recommended_goal"]])
