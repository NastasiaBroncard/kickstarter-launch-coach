"""
app.py - the web page creators use.  Run it with:   streamlit run app.py
"""
import datetime as dt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Kickstarter Launch Coach", page_icon="🚀", layout="wide")


@st.cache_resource(show_spinner="Loading the model and 146,036 past campaigns (about 30 seconds)...")
def load_coach():
    import coach
    return coach


coach = load_coach()


@st.cache_data
def near_misses_2025():
    test = pd.read_parquet(coach.DATA / "slice_test.parquet")
    test = test[test["blurb"].fillna("").str.len() > 20]
    return test[test["near_miss"] == 1]


# ---------- Default draft (what the form shows first) ----------
DEFAULT = {"name": "Pocket Dungeon: a 2-player card game",
           "blurb": "A fast two-player dungeon card game you can play in 15 minutes",
           "parent_category": "Games", "subcategory": "Tabletop Games",
           "country": "US", "state": "MA", "loc_type": "Town",
           "goal_usd": 25000.0, "duration_days": 45.0, "min_goal_usd": 0.0,
           "launch_date": dt.date.today() + dt.timedelta(days=30),
           "created_date": dt.date.today() - dt.timedelta(days=20)}
for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("actual", None)

# ---------- Sidebar: load a real 2025 near-miss for the demo ----------
with st.sidebar:
    st.header("Demo")
    st.caption("Load a real 2025 campaign that raised 50-99% of its goal and got $0. "
               "The coach only sees what the creator knew on launch day.")
    if st.button("Load a random 2025 near-miss"):
        row = near_misses_2025().sample(1).iloc[0]
        d = coach.draft_from_row(row)
        for k in ["name", "blurb", "parent_category", "subcategory", "country", "state", "loc_type",
                  "goal_usd", "duration_days"]:
            st.session_state[k] = d[k] if d[k] is not None else ""
        st.session_state["launch_date"] = d["launch_date"].date()
        st.session_state["created_date"] = d["created_date"].date()
        st.session_state["min_goal_usd"] = 0.0
        st.session_state["actual"] = (f"What really happened: raised "
                                      f"${row['post_usd_pledged']:,.0f} of ${row['goal_usd']:,.0f} "
                                      f"({row['post_pct_funded']:.0f}%) and got $0.")
        st.rerun()
    if st.session_state["actual"]:
        st.info(st.session_state["actual"])

# ---------- Main page ----------
st.title("🚀 Kickstarter Launch Coach")
st.write("Get feedback on your campaign **before** you launch, while you can still change "
         "your goal, length and pitch. On Kickstarter, a campaign that reaches 85% of its goal gets $0.")

subcats = coach.meta.groupby("parent_category")["subcategory"].unique()
c1, c2 = st.columns(2)
with c1:
    st.text_input("Campaign title", key="name")
    st.text_area("Blurb (short pitch, max 135 characters)", key="blurb", height=90)
    parents = sorted(subcats.index)
    st.selectbox("Category", parents, key="parent_category")
    options = sorted(s for s in subcats.get(st.session_state["parent_category"], []) if s)
    if st.session_state["subcategory"] not in options:
        options = [st.session_state["subcategory"]] + options
    st.selectbox("Subcategory", options, key="subcategory")
with c2:
    st.number_input("Funding goal (USD)", min_value=1.0, step=500.0, key="goal_usd")
    st.number_input("Minimum you really need (USD, optional)", min_value=0.0, step=500.0,
                    key="min_goal_usd")
    st.number_input("Campaign length (days)", min_value=1.0, max_value=60.0, key="duration_days")
    st.date_input("Planned launch date", key="launch_date")
    cc1, cc2 = st.columns(2)
    cc1.text_input("Country code", key="country")
    cc2.text_input("State / region", key="state")

if st.button("Get coaching", type="primary"):
    draft = {k: st.session_state[k] for k in DEFAULT}
    draft["launch_date"] = pd.Timestamp(draft["launch_date"])
    draft["created_date"] = pd.Timestamp(draft["created_date"])
    draft["min_goal_usd"] = draft["min_goal_usd"] or None
    with st.spinner("The coach is working: scoring, searching similar campaigns, checking the goal..."):
        try:
            st.session_state["result"] = coach.run_coach(draft)
            st.session_state["draft"] = draft
            st.session_state.pop("plain", None)
            st.session_state.pop("picked_score", None)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

res = st.session_state.get("result")
if res:
    st.divider()
    m1, m2, m3 = st.columns(3)
    if res["original_score"] is not None:
        m1.metric("Chance of funding: your draft", f"{res['original_score']:.0%}",
                  help="From our Project 1 model. An estimate, not a promise.")
    if res["new_score"] is not None and res["original_score"] is not None:
        m2.metric("With the coach's fixes", f"{res['new_score']:.0%}",
                  f"{(res['new_score'] - res['original_score']) * 100:+.0f} points")
    m3.metric("How close the similar campaigns are", str(res["confidence"] or "n/a"))

    st.markdown(res["report"] or "_No report returned._")

    if res["peers"]:
        with st.expander("Similar past campaigns the coach looked at"):
            st.dataframe(pd.DataFrame(res["peers"]).drop_duplicates("id"), hide_index=True)

    with st.expander(f"What the agent did ({len(res['trace'])} tool calls, mode: {res['mode']})"):
        for i, t in enumerate(res["trace"], 1):
            st.markdown(f"**{i}. {t['tool']}** with `{t['input']}`")
            st.json(t["output"], expanded=False)
    st.caption(f"{res['seconds']} seconds · {res['tokens']:,} tokens")

    # ---------- The creator stays in control: accept or skip each change ----------
    changes = res.get("changes_tested")
    if isinstance(changes, dict) and changes:
        st.divider()
        st.subheader("You decide: keep the changes you like")
        st.caption("The coach suggests; you choose. Tick the changes you accept, then re-score.")
        draft0 = st.session_state["draft"]
        labels = {"goal_usd": "Funding goal", "duration_days": "Campaign length (days)",
                  "blurb": "Blurb", "name": "Title", "launch_date": "Launch date"}

        def show(k, v):
            if v is None:
                return "-"
            if k == "goal_usd":
                return f"${float(v):,.0f}"
            if k == "launch_date":
                return str(pd.Timestamp(v).date())
            if k == "duration_days":
                return f"{float(v):.0f}"
            return f'"{v}"'

        picked = {}
        for k, v in changes.items():
            if st.checkbox(f"**{labels.get(k, k)}:** {show(k, draft0.get(k))} → {show(k, v)}",
                           value=True, key=f"pick_{k}_{hash(str(v))}"):
                picked[k] = v
        if st.button("Re-score with my picks"):
            r = coach.tool_score_draft(draft0, picked)
            st.session_state["picked_score"] = (r["score"], r["risk_band"], len(picked))
        if st.session_state.get("picked_score") and res["original_score"] is not None:
            score, band, n = st.session_state["picked_score"]
            st.metric(f"Chance of funding with your {n} accepted change(s)", f"{score:.0%}",
                      f"{(score - res['original_score']) * 100:+.0f} points vs. your draft ({band})")

    st.divider()
    st.subheader("Compare with today's options")
    with st.expander("Generic Kickstarter tips (the same advice every creator gets)"):
        st.markdown(coach.GENERIC_TIPS)
    if st.button("Run plain AI (no model, no data, no tools)"):
        with st.spinner("Asking the plain AI..."):
            st.session_state["plain"] = coach.run_plain_ai(st.session_state["draft"])
    if st.session_state.get("plain"):
        st.markdown(st.session_state["plain"]["report"])
