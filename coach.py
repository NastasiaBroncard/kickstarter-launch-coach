"""
coach.py - the "brain" of the Kickstarter Launch Coach.

The coach is an AI model (called through MIT's Parley API) that has 3 tools:
  1. score_draft            -> our Project 1 model (Model 4) predicts the chance of funding
  2. find_similar_campaigns -> Mary's search over 146,036 past campaigns (2019-2024)
  3. check_goal             -> plain math: is the goal realistic compared with similar campaigns?

The AI decides which tools to call and in what order (that is what makes it "agentic"),
then writes the advice. Numbers always come from the tools, never from the AI's imagination.
"""
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).parent
DATA = HERE / "data"
load_dotenv(HERE / "parley_settings.txt")   # your key + Parley address (never upload this file)
load_dotenv(HERE / ".env")


# =============================================================================
# 1. LOAD EVERYTHING ONCE (models from Project 1 + Mary's similar-campaign index)
# =============================================================================
model4 = joblib.load(DATA / "model4.joblib")          # Project 1, Model 4
grader = joblib.load(DATA / "blurb_grader.joblib")     # Project 1, blurb grader
FEATURES = list(model4.feature_names_in_)              # the 192 inputs Model 4 expects
CATS = ["parent_category", "subcategory", "loc_state", "loc_type",
        "country", "launch_month", "launch_weekday"]
known = {c: [f[len(c) + 1:] for f in FEATURES if f.startswith(c + "_")] for c in CATS}

# Same text encoder as Model 4 and Mary's index (downloads ~90 MB the first time)
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

meta = pd.read_parquet(DATA / "peer_meta.parquet")             # facts on 146,036 campaigns
E = np.load(DATA / "peer_emb.npy").astype(np.float32)           # matching blurb embeddings
assert len(meta) == len(E), "peer_meta.parquet and peer_emb.npy don't line up"


# =============================================================================
# 2. MARY'S FUNCTIONS (copied from "Step 2) Build Knowledge", unchanged)
# =============================================================================
def build_inputs(d):
    """Draft fields -> one row of Model 4's inputs (blurb score added in intake)."""
    launch = pd.Timestamp(d["launch_date"])
    created = pd.Timestamp(d["created_date"])
    prep = max((launch - created).total_seconds() / 86400, 0)
    name, blurb = d.get("name") or "", d.get("blurb") or ""

    row = dict.fromkeys(FEATURES, 0)
    row.update({"log_goal_usd": np.log1p(d["goal_usd"]),
                "duration_days": d["duration_days"],
                "log_prep_days": np.log1p(prep),
                "name_len": len(name),
                "blurb_len": len(blurb)})

    labels = {"parent_category": d["parent_category"],
              "subcategory": f'{d["parent_category"]} / {d["subcategory"]}',
              "loc_state": f'{d["country"]} / {d.get("state", "")}',
              "loc_type": d.get("loc_type", "Town"),
              "country": d["country"],
              "launch_month": str(launch.month),
              "launch_weekday": launch.day_name()}
    notes = []
    for col, val in labels.items():
        if val not in known[col]:
            if "other" in known[col]:
                val = "other"
            else:
                notes.append(f"{col} '{val}' not seen in training")
                continue
        row[f"{col}_{val}"] = 1
    return row, notes


def risk_band(score):
    # Cutoffs follow Project 1's brackets
    return "low risk" if score >= 0.6 else ("medium risk" if score >= 0.4 else "high risk")


def intake(d):
    row, notes = build_inputs(d)
    emb = encoder.encode([d.get("blurb") or ""], normalize_embeddings=True)
    row["blurb_score"] = float(grader.predict_proba(emb)[0, 1])
    X = pd.DataFrame([row])[FEATURES]
    score = float(model4.predict_proba(X)[0, 1])
    return {"score": round(score, 3), "band": risk_band(score),
            "blurb_score": round(row["blurb_score"], 3), "notes": notes}


def find_peers(blurb, parent_category, subcategory, goal_usd, k=10,
               funded_only=False, at_least_goal=False, min_pool=50):
    q = encoder.encode([blurb or ""], normalize_embeddings=True)[0].astype(np.float32)

    # 1. Same subcategory; fall back to parent category if too few
    pool = (meta["parent_category"] == parent_category) & (meta["subcategory"] == subcategory)
    level = "subcategory"
    if pool.sum() < min_pool:
        pool = meta["parent_category"] == parent_category
        level = "parent category"

    # 2. Similar goal size: within 3x either way, widen to 10x if too few
    g = meta["goal_usd"]
    for band in (3, 10):
        in_band = pool & g.between(goal_usd / band, goal_usd * band)
        if in_band.sum() >= min_pool:
            break
    pool = in_band

    if at_least_goal:
        pool &= g >= goal_usd
    if funded_only:
        pool &= meta["funded"] == 1

    # 3. Rank what's left by blurb meaning
    idx = np.flatnonzero(pool.to_numpy())
    sims = E[idx] @ q
    top = idx[np.argsort(-sims)[:k]]
    out = meta.iloc[top].copy()
    out.insert(0, "similarity", (E[top] @ q).round(3))
    info = {"match_level": level, "goal_band": f"within {band}x", "pool_size": len(idx)}
    return out, info


def confidence_flag(avg_similarity):
    # Mary's suggested cutoffs (from her 10-campaign retrieval check)
    if pd.isna(avg_similarity):
        return "low"
    return "high" if avg_similarity >= 0.5 else ("medium" if avg_similarity >= 0.4 else "low")


def to_records(df):
    """DataFrame -> plain list of dicts that can be turned into JSON."""
    return json.loads(df.to_json(orient="records"))


# =============================================================================
# 3. THE 3 TOOLS THE AI CAN USE
# =============================================================================
ALLOWED_CHANGES = {"goal_usd": float, "duration_days": float, "blurb": str,
                   "name": str, "launch_date": str}


def tool_score_draft(draft, changes=None):
    """Tool 1: score the draft with Model 4, optionally with some fields changed (what-if)."""
    clean = {}
    for k, v in (changes or {}).items():
        if k in ALLOWED_CHANGES and v not in (None, ""):
            clean[k] = ALLOWED_CHANGES[k](v)
    r = intake({**draft, **clean})
    return {"score": r["score"], "risk_band": r["band"], "blurb_quality_score": r["blurb_score"],
            "changes_tested": clean or "none (original draft)", "warnings": r["notes"]}


def tool_find_similar_campaigns(draft, funded_only=True, at_least_goal=False, k=5):
    """Tool 2: Mary's search. Same subcategory, similar goal size, closest blurb meaning."""
    k = int(min(max(k, 1), 10))
    peers, info = find_peers(draft["blurb"], draft["parent_category"], draft["subcategory"],
                             draft["goal_usd"], k=k, funded_only=bool(funded_only),
                             at_least_goal=bool(at_least_goal))
    avg = float(peers["similarity"].mean()) if len(peers) else float("nan")
    cols = ["id", "name", "year", "goal_usd", "pledged_usd", "backers", "funded", "similarity"]
    rows = to_records(peers[cols])
    for r, b in zip(rows, peers["blurb"].fillna("")):
        r["blurb"] = b[:140]
    return {"campaigns": rows, "search_info": info,
            "average_similarity": None if pd.isna(avg) else round(avg, 3),
            "confidence": confidence_flag(avg)}


def tool_check_goal(draft):
    """Tool 3: plain math on the 30 most similar past campaigns (funded or not).

    For a goal G, the share of similar campaigns that raised at least G is a rough,
    honest estimate of "how often a goal like this was reached". We recommend a goal
    that about half of similar campaigns reached (40th-50th percentile of amount raised),
    and never go below the creator's own minimum.
    """
    goal = float(draft["goal_usd"])
    min_goal = draft.get("min_goal_usd")
    peers, info = find_peers(draft["blurb"], draft["parent_category"], draft["subcategory"],
                             goal, k=30)
    raised = peers["pledged_usd"].dropna()
    if len(raised) < 10:
        return {"recommendation": "not enough info",
                "reason": f"only {len(raised)} similar campaigns found", "search_info": info}

    share_reached = float((raised >= goal).mean())
    median_raised = float(raised.median())
    low, high = float(raised.quantile(0.40)), median_raised
    out = {"your_goal_usd": goal,
           "similar_campaigns_checked": int(len(raised)),
           "share_that_raised_your_goal_or_more": round(share_reached, 2),
           "median_amount_raised_usd": round(median_raised),
           "confidence": confidence_flag(float(peers["similarity"].mean())),
           "search_info": info}

    if share_reached >= 0.5:
        out.update(recommendation="keep",
                   reason="at least half of similar campaigns raised this much or more")
    else:
        low, high = round(low, -2), round(high, -2)
        if min_goal:
            low, high = max(low, float(min_goal)), max(high, float(min_goal))
        if min_goal and float(min_goal) >= goal:
            out.update(recommendation="keep (creator minimum)",
                       reason="similar campaigns usually raised less, but the creator says "
                              "this is the minimum they need: flag the risk instead of cutting")
        else:
            out.update(recommendation="lower",
                       recommended_range_usd=[low, high],
                       reason="fewer than half of similar campaigns raised your goal; "
                              "a goal in this range was reached by about half of them")
    # 3 examples close to the recommendation, so the AI can cite real campaigns
    ex = peers.sort_values("similarity", ascending=False).head(3)
    out["example_campaigns"] = to_records(ex[["id", "name", "year", "goal_usd",
                                              "pledged_usd", "funded"]])
    return out


TOOLS = [
    {"type": "function", "function": {
        "name": "score_draft",
        "description": "Score the draft with our Project 1 machine-learning model (predicted chance "
                       "of getting funded, 0-1, plus a risk band). Call with no changes for the "
                       "original draft; pass 'changes' to test a what-if version.",
        "parameters": {"type": "object", "properties": {
            "changes": {"type": "object", "description": "Fields to change for a what-if score.",
                        "properties": {
                            "goal_usd": {"type": "number"},
                            "duration_days": {"type": "number"},
                            "blurb": {"type": "string"},
                            "name": {"type": "string"},
                            "launch_date": {"type": "string", "description": "YYYY-MM-DD"}}}}}}},
    {"type": "function", "function": {
        "name": "find_similar_campaigns",
        "description": "Find past Kickstarter campaigns (2019-2024) most similar to the draft: same "
                       "subcategory, similar goal size, closest blurb meaning. Returns name, id, "
                       "goal, amount raised, backers, and a confidence flag for how close they are.",
        "parameters": {"type": "object", "properties": {
            "funded_only": {"type": "boolean", "description": "Only campaigns that got funded."},
            "at_least_goal": {"type": "boolean",
                              "description": "Only campaigns whose goal was >= the draft's goal."},
            "k": {"type": "integer", "description": "How many to return (1-10)."}}}}},
    {"type": "function", "function": {
        "name": "check_goal",
        "description": "Check whether the funding goal is realistic: compares it with what the 30 "
                       "most similar past campaigns actually raised. Returns keep/lower and a "
                       "recommended dollar range that never goes below the creator's minimum.",
        "parameters": {"type": "object", "properties": {}}}},
]


def call_tool(name, args, draft):
    if name == "score_draft":
        return tool_score_draft(draft, args.get("changes"))
    if name == "find_similar_campaigns":
        return tool_find_similar_campaigns(draft, args.get("funded_only", True),
                                           args.get("at_least_goal", False), args.get("k", 5))
    if name == "check_goal":
        return tool_check_goal(draft)
    return {"error": f"unknown tool {name}"}


# =============================================================================
# 4. THE AGENT LOOP
# =============================================================================
SYSTEM_PROMPT = """You are a pre-launch coach for Kickstarter creators. A creator shares a draft \
campaign before launch, while they can still change the goal, length and text.

You have 3 tools: score_draft, find_similar_campaigns, check_goal. Use them; decide the order yourself.
A good process: score the original draft, look at similar funded campaigns, check the goal, \
propose 2-3 concrete fixes (goal, campaign length, blurb wording, launch timing), write a better \
blurb (max 135 characters, Kickstarter's limit), then call score_draft ONCE MORE with all your \
proposed changes together so the creator sees the new score.

Rules:
- Only use numbers that came from the tools. Never invent numbers, campaigns or statistics.
- When you mention a past campaign, give its name and year.
- Never promise funding. Scores are estimates from a model that runs a bit optimistic on recent campaigns.
- If confidence is "low", say the similar campaigns are only a loose match.
- Never suggest a goal below the creator's minimum (min_goal_usd), if they gave one.
- If the draft already looks strong and check_goal says keep, say so. Don't change things for the sake of it.
- If a tool says "not enough info", say that instead of guessing.

Write the final answer in short markdown, for the creator, with these sections:
### Verdict (one sentence)
### Funding goal
### Fixes (numbered; for each: what to change and why, citing a campaign or tool result)
### Rewritten blurb
### Score: before -> after
_Scores are estimates, not a promise of funding._"""


def draft_for_prompt(draft):
    keep = ["name", "blurb", "parent_category", "subcategory", "country", "state",
            "goal_usd", "min_goal_usd", "duration_days", "launch_date"]
    return {k: str(draft[k]) if k == "launch_date" else draft.get(k) for k in keep if k in draft}


def get_client():
    key, url = os.getenv("PARLEY_API_KEY"), os.getenv("PARLEY_BASE_URL")
    if not key or not url or not os.getenv("PARLEY_MODEL"):
        raise RuntimeError("Paste your Parley key into parley_settings.txt and save it")
    if "PASTE" in key:
        raise RuntimeError("Paste your Parley key into parley_settings.txt (replace PASTE-YOUR-KEY-HERE) and save it")
    return OpenAI(api_key=key, base_url=url)


def run_coach(draft, max_steps=8):
    """Runs the agent. Returns the report plus everything it did, for the app and for testing."""
    client, model = get_client(), os.getenv("PARLEY_MODEL")
    t0, tokens, trace = time.time(), 0, []
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Here is my draft campaign:\n"
                                            + json.dumps(draft_for_prompt(draft), indent=2)}]
    report, mode = None, "agent (AI chooses tools)"
    try:
        for _ in range(max_steps):
            resp = client.chat.completions.create(model=model, messages=messages,
                                                  tools=TOOLS, temperature=0.2)
            tokens += getattr(resp.usage, "total_tokens", 0) or 0
            msg = resp.choices[0].message
            if not msg.tool_calls:
                report = msg.content
                break
            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = call_tool(tc.function.name, args, draft)
                trace.append({"tool": tc.function.name, "input": args, "output": result})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, default=str)})
        if report is None:  # hit the step limit: ask for the final answer without tools
            messages.append({"role": "user", "content": "Write the final answer now."})
            resp = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
            tokens += getattr(resp.usage, "total_tokens", 0) or 0
            report = resp.choices[0].message.content
    except Exception as e:
        if trace or "tool" not in str(e).lower():
            raise
        # The model doesn't support tool calling: fall back to a fixed recipe
        report, trace, extra = run_fixed_recipe(client, model, draft)
        tokens += extra
        mode = "fixed recipe (model has no tool calling)"

    return {"report": report, "trace": trace, "mode": mode,
            "seconds": round(time.time() - t0, 1), "tokens": tokens, **summarize(trace)}


def run_fixed_recipe(client, model, draft):
    """Backup plan: Python calls the tools in a fixed order, the AI only writes the advice."""
    trace = []
    for name, args in [("score_draft", {}), ("find_similar_campaigns", {"funded_only": True}),
                       ("check_goal", {})]:
        trace.append({"tool": name, "input": args, "output": call_tool(name, args, draft)})
    prompt = (SYSTEM_PROMPT + "\n\nYou cannot call tools; here are their results:\n"
              + json.dumps(trace, default=str)
              + '\n\nAt the very end, add one line: CHANGES: {json of the fields you would change, '
                'using only goal_usd, duration_days, blurb}')
    resp = client.chat.completions.create(model=model, temperature=0.2, messages=[
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(draft_for_prompt(draft))}])
    text = resp.choices[0].message.content or ""
    if "CHANGES:" in text:
        text, raw = text.rsplit("CHANGES:", 1)
        try:
            changes = json.loads(raw.strip().strip("`"))
            new = call_tool("score_draft", {"changes": changes}, draft)
            trace.append({"tool": "score_draft", "input": {"changes": changes}, "output": new})
            text += f"\n\n**Re-scored with these changes:** {new['score']} ({new['risk_band']})"
        except ValueError:
            pass
    return text, trace, getattr(resp.usage, "total_tokens", 0) or 0


def summarize(trace):
    """Pull the key numbers out of what the agent did (for the app and the results table)."""
    scores = [t for t in trace if t["tool"] == "score_draft"]
    original = next((t["output"]["score"] for t in scores
                     if t["output"]["changes_tested"] == "none (original draft)"), None)
    changed = [t for t in scores if t["output"]["changes_tested"] != "none (original draft)"]
    goal = next((t["output"] for t in trace if t["tool"] == "check_goal"), {})
    peers = [p for t in trace if t["tool"] == "find_similar_campaigns"
             for p in t["output"]["campaigns"]]
    confidence = next((t["output"]["confidence"] for t in trace
                       if t["tool"] == "find_similar_campaigns"), goal.get("confidence"))
    return {"original_score": original,
            "new_score": changed[-1]["output"]["score"] if changed else None,
            "changes_tested": changed[-1]["output"]["changes_tested"] if changed else None,
            "goal_recommendation": goal.get("recommendation"),
            "recommended_range_usd": goal.get("recommended_range_usd"),
            "confidence": confidence,
            "peers": peers}


# =============================================================================
# 5. BENCHMARKS
#   (a) Generic tips: the same checklist for every creator (roughly today's process)
#   (b) Plain AI: the same AI with NO model, NO search, NO tools
# =============================================================================
GENERIC_TIPS = """**Standard pre-launch checklist** (identical for every campaign):
1. Set the lowest goal that still lets you deliver the project. Funding is all-or-nothing.
2. Keep the campaign around 30 days; longer campaigns don't usually raise more.
3. Write a clear, specific blurb: say what the project is and who it's for.
4. Build an audience before launch (email list, social media), so day one is strong.
5. Make a short video and show the project in photos.
6. Offer a few clear reward tiers at sensible prices, plus an early-bird reward.
7. Avoid launching around major holidays, and plan time to post updates during the campaign."""


def run_generic_tips(draft):
    """Benchmark (a): no AI, no data. Every creator gets the same text."""
    return {"report": GENERIC_TIPS, "seconds": 0.0, "tokens": 0}



def run_plain_ai(draft):
    client, model = get_client(), os.getenv("PARLEY_MODEL")
    t0 = time.time()
    resp = client.chat.completions.create(model=model, temperature=0.2, messages=[
        {"role": "system", "content": "You are a pre-launch coach for Kickstarter creators. Give "
         "short feedback on this draft: is the funding goal right, 2-3 fixes, and a rewritten "
         "blurb (max 135 characters)."},
        {"role": "user", "content": json.dumps(draft_for_prompt(draft), indent=2)}])
    return {"report": resp.choices[0].message.content, "seconds": round(time.time() - t0, 1),
            "tokens": getattr(resp.usage, "total_tokens", 0) or 0}


# =============================================================================
# 6. HELPER: turn a real 2025 campaign into a draft "as it looked on launch day"
# =============================================================================
def parse(s):
    try:
        d = json.loads(s) if isinstance(s, str) else {}
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


def draft_from_row(c):
    cat, loc = parse(c["category"]), parse(c["location"])
    return {"name": c["name"], "blurb": c["blurb"],
            "parent_category": c["parent_category"], "subcategory": cat.get("name"),
            "country": c["country"], "state": loc.get("state"), "loc_type": loc.get("type"),
            "goal_usd": float(c["goal_usd"]), "duration_days": float(c["duration_days"]),
            "launch_date": pd.to_datetime(int(c["launched_at"]), unit="s"),
            "created_date": pd.to_datetime(int(c["created_at"]), unit="s"),
            "min_goal_usd": None}
