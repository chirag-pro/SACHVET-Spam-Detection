"""Check whether a message looks fake (spam / scam) or normal.

The model is trained once with `python train.py`; this app only loads it.
Nothing the user pastes is written to disk or to any database.
"""
import html as _html
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---- EDIT THESE TWO LINES -------------------------------------------------------------
APP_NAME = "Sachvet"   # your product name: shown in the browser tab and on every page
FEEDBACK_URL = ""              # paste your Google Form link here to show the feedback buttons
# ---------------------------------------------------------------------------------------

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model.pkl"
METRICS_PATH = ROOT / "assets" / "metrics.json"
DATA_PATH = ROOT / "assets" / "clean_dataset.csv"

ACCENT, CYAN, SPAM_C, HAM_C = "#6366F1", "#22D3EE", "#F43F5E", "#10B981"
MUTED, BORDER, CARD = "#9CA3AF", "#1F2937", "#111827"
st.set_page_config(page_title=f"{APP_NAME} - Check any message", page_icon=":material/shield:",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(900px 480px at 50% -8%, rgba(99,102,241,.22), transparent 62%), #0B0F19; }}
#MainMenu, footer, section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; }}
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: none; }} }}
@keyframes pulse {{ 0%,100% {{ opacity: 1; }} 50% {{ opacity: .4; }} }}

.brand {{ display: flex; align-items: center; gap: .6rem; font-weight: 700; color: #F9FAFB; font-size: 1.05rem; }}
.logo {{ width: 30px; height: 30px; border-radius: 9px; display: inline-flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, {ACCENT}, {CYAN}); color: #fff; font-size: 1rem; }}
.hero {{ text-align: center; margin: 2.4rem 0 1.8rem; animation: fadeUp .5s ease both; }}
.hero .tag {{ display: inline-flex; align-items: center; gap: .5rem; font-size: .74rem; font-weight: 600; letter-spacing: .08em;
  text-transform: uppercase; color: {CYAN}; background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.25);
  padding: .3rem .75rem; border-radius: 999px; }}
.hero .dot {{ width: 7px; height: 7px; border-radius: 50%; background: {CYAN}; animation: pulse 2s infinite; }}
.hero h1 {{ font-size: 2.8rem; font-weight: 800; line-height: 1.08; letter-spacing: -.03em; color: #F9FAFB; margin: 1rem 0 .8rem; }}
.hero h1 span {{ background: linear-gradient(90deg, #818CF8, {CYAN}); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.hero p {{ color: #AEB6C4; font-size: 1.05rem; max-width: 560px; margin: 0 auto; line-height: 1.6; }}

.label {{ font-size: .78rem; font-weight: 600; color: {MUTED}; text-transform: uppercase; letter-spacing: .07em; margin: 1.2rem 0 .45rem; }}
.stTextArea textarea {{ background: {CARD}; border: 1px solid #2A3448; border-radius: 16px; font-size: 1rem; color: #F3F4F6; padding: 1rem; }}
.stTextArea textarea:focus {{ border-color: {ACCENT}; box-shadow: 0 0 0 1px {ACCENT}, 0 0 28px rgba(99,102,241,.25); }}
.stButton > button {{ border-radius: 12px; border: 1px solid #2A3448; background: {CARD}; color: #D1D5DB; font-weight: 500; font-size: .85rem; transition: all .2s ease; }}
.stButton > button:hover {{ border-color: {ACCENT}; color: #fff; transform: translateY(-1px); }}
.stButton > button[kind="primary"] {{ background: linear-gradient(90deg, {ACCENT}, #7C3AED); border: none; color: #fff; font-weight: 600; font-size: 1rem; padding: .7rem 1rem; }}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.12); box-shadow: 0 8px 26px rgba(99,102,241,.4); }}
div[data-testid="stSegmentedControl"] button {{ font-weight: 500; }}

.result {{ border-radius: 20px; padding: 1.6rem 1.7rem; border: 1px solid; margin-top: 1.6rem; animation: fadeUp .45s ease both; }}
.result.spam {{ background: linear-gradient(160deg, rgba(244,63,94,.14), rgba(244,63,94,.04)); border-color: rgba(244,63,94,.5); }}
.result.ham {{ background: linear-gradient(160deg, rgba(16,185,129,.14), rgba(16,185,129,.04)); border-color: rgba(16,185,129,.5); }}
.result .meta {{ font-size: .78rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .07em; font-weight: 600; }}
.result .verdict {{ font-size: 2rem; font-weight: 800; letter-spacing: -.02em; margin: .3rem 0 .2rem; }}
.result.spam .verdict {{ color: {SPAM_C}; }} .result.ham .verdict {{ color: {HAM_C}; }}
.result .desc {{ color: #CBD5E1; font-size: .98rem; line-height: 1.55; }}
.bar {{ display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #1F2937; margin: 1.2rem 0 .5rem; }}
.bar .s {{ background: {SPAM_C}; }} .bar .h {{ background: {HAM_C}; }}
.bar-l {{ display: flex; justify-content: space-between; font-size: .85rem; color: #CBD5E1; }}
.chips {{ display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .6rem; }}
.chip {{ font-size: .82rem; padding: .3rem .7rem; border-radius: 999px; background: rgba(244,63,94,.12); border: 1px solid rgba(244,63,94,.35); color: #FDA4AF; }}
.chip.w {{ background: rgba(99,102,241,.12); border-color: rgba(99,102,241,.35); color: #A5B4FC; }}
.result.unsure {{ background: linear-gradient(160deg, rgba(245,158,11,.14), rgba(245,158,11,.04)); border-color: rgba(245,158,11,.5); }}
.result.unsure .verdict {{ color: #F59E0B; }}
.note {{ color: {MUTED}; font-size: .83rem; margin-top: 1rem; line-height: 1.55; }}
.trust {{ display: flex; flex-wrap: wrap; justify-content: center; gap: .5rem; margin: 0 0 1.4rem; }}
.trust span {{ font-size: .82rem; color: #A7F3D0; background: rgba(16,185,129,.1); border: 1px solid rgba(16,185,129,.3);
  padding: .35rem .8rem; border-radius: 999px; }}
.calm {{ text-align: center; color: #AEB6C4; font-size: .9rem; margin: -.2rem 0 .4rem; }}
.soon-title {{ font-size: .78rem; font-weight: 600; color: {MUTED}; text-transform: uppercase; letter-spacing: .07em; margin: 2.2rem 0 -1.2rem; }}

.soon {{ margin-top: 2.2rem; padding: 1rem 1.2rem; border: 1px dashed #2A3448; border-radius: 14px; display: flex; gap: .9rem; align-items: center; }}
.soon b {{ color: #E5E7EB; font-size: .92rem; }} .soon span {{ color: {MUTED}; font-size: .85rem; }}
.soon .pill {{ font-size: .7rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: {CYAN}; border: 1px solid rgba(34,211,238,.35); border-radius: 999px; padding: .2rem .6rem; white-space: nowrap; }}
.foot {{ text-align: center; color: #6B7280; font-size: .78rem; margin-top: 1.6rem; }}
.kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px; padding: 1.1rem 1.25rem; height: 100%; min-height: 118px;
  animation: fadeUp .5s ease both; transition: transform .2s ease, border-color .2s ease; }}
.kpi:hover {{ transform: translateY(-3px); border-color: rgba(99,102,241,.55); }}
.kpi .k {{ font-size: .76rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }}
.kpi .v {{ font-size: 1.9rem; font-weight: 700; margin-top: .35rem; color: #F9FAFB; letter-spacing: -.02em; }}
.kpi .n {{ font-size: .82rem; color: {MUTED}; margin-top: .15rem; }}
.card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 16px; padding: 1.25rem 1.4rem; animation: fadeUp .5s ease both; }}
.card ul {{ margin: 0 0 0 1.1rem; padding: 0; }}
.card li {{ color: #AEB6C4; font-size: .94rem; line-height: 1.7; }}
.page-title {{ font-size: 1.9rem; font-weight: 700; letter-spacing: -.01em; margin: 1.2rem 0 0; color: #F9FAFB; }}
.page-sub {{ color: {MUTED}; margin: .25rem 0 1.4rem; }}
.section {{ font-size: 1.05rem; font-weight: 600; color: #F3F4F6; margin: 2rem 0 .8rem; }}
</style>""", unsafe_allow_html=True)


def html(block: str) -> None:
    st.markdown("\n".join(l.strip() for l in block.strip().splitlines()), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load model.pkl and the per-word weights used for the 'words we noticed' chips."""
    pipe = joblib.load(MODEL_PATH)
    word_vec = pipe.named_steps["features"].transformer_list[0][1]  # word TF-IDF is the first block
    clf = pipe.named_steps["clf"]
    weights = clf.coef_[0][: len(word_vec.vocabulary_)]  # positive = pushes towards spam
    return pipe, word_vec, weights


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


if not (MODEL_PATH.exists() and METRICS_PATH.exists() and DATA_PATH.exists()):
    st.error("Model files not found. Run `python train.py` once, then restart the app.")
    st.stop()

model, vectorizer, ratio = load_model()

M, DF = load_metrics(), load_dataset()
SPAM_N, HAM_N, TOTAL = M["class_counts"]["spam"], M["class_counts"]["ham"], M["total_messages"]
ACC, REP = M["test_accuracy"], M["report"]


def header() -> None:
    html(f'<div class="brand"><span class="logo">&#10003;</span>{_html.escape(APP_NAME)}</div>')


def narrow() -> None:
    st.markdown("<style>.block-container{max-width:780px}</style>", unsafe_allow_html=True)


def wide() -> None:
    st.markdown("<style>.block-container{max-width:1120px}</style>", unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "") -> str:
    return f'<div class="kpi"><div class="k">{label}</div><div class="v">{value}</div><div class="n">{note}</div></div>'


def title(text: str, sub: str) -> None:
    html(f'<h1 class="page-title">{text}</h1><p class="page-sub">{sub}</p>')


def section(text: str) -> None:
    html(f'<div class="section">{text}</div>')


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif", color="#CBD5E1"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15))
    fig.update_xaxes(gridcolor="#1F2937", zeroline=False)
    fig.update_yaxes(gridcolor="#1F2937", zeroline=False)
    return fig


def plot(fig: go.Figure, height: int = 340) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch", config={"displayModeBar": False})


CHANNELS = ["SMS", "WhatsApp", "Telegram", "Email"]
SAMPLES = {
    "Prize scam": "Congratulations! You won a free prize. Claim your cash reward now by calling 09061701461.",
    "Job scam": "Hiring part time! Earn Rs 5000 daily by liking videos. Pay Rs 500 registration and join our Telegram group.",
    "Delivery update": "Your Swiggy order has been delivered. Enjoy your meal! Please rate the restaurant in the app.",
    "Normal chat": "Hi, can you call me tomorrow? I will be free after lunch.",
}
SIGNALS = [
    ("Contains a link", r"https?://|www\.|\b\w+\.(com|co\.uk|in|xyz|top|info)\b|bit\.ly"),
    ("Phone number to call or text", r"\b\d{9,}\b"),
    ("Money or prize mentioned", r"[£$₹€]|\b(rs\.?|inr|usd)\s?\d|\b(win|won|winner|prize|reward|cash|lottery|free)\b"),
    ("Urgency or pressure", r"\b(urgent|immediately|expires?|last chance|act now|hurry|limited time|today only|now)\b"),
    ("Asks for sensitive details", r"\b(otp|password|pin|cvv|kyc|verify|account (is )?(blocked|suspended))\b"),
]


SPAM_AT, UNSURE_AT = 0.65, 0.35  # spam probability: >= SPAM_AT suspicious, UNSURE_AT..SPAM_AT not sure

# What to do next, per channel (India). Shown for context; it never changes the verdict.
CHANNEL_ADVICE = {
    "SMS": [
        "Do not tap links or call numbers in an unknown SMS.",
        "Report spam SMS by sending the details to <b>1909</b> (your operator's spam complaint line).",
        "You can also report it on <b>Sanchar Saathi (Chakshu)</b>: sancharsaathi.gov.in",
    ],
    "WhatsApp": [
        "Do not reply, tap links, scan QR codes or share OTP / UPI PIN with an unknown sender.",
        "In the chat, tap the sender's name, then <b>Block and Report</b>.",
        "Fraud by WhatsApp can also be reported on <b>Sanchar Saathi (Chakshu)</b>: sancharsaathi.gov.in",
    ],
    "Telegram": [
        "Do not join 'investment', 'task' or 'earn money' groups, and never share login codes or OTP.",
        "Use Telegram's <b>Report</b> option on the message or group, then leave and block it.",
        "Be extra careful: Telegram scams often start with a friendly message from a stranger.",
    ],
    "Email": [
        "Check the real sender address, not just the display name, and do not open attachments.",
        "Do not use links in the email. Type your bank's or company's website yourself.",
        "Use <b>Report phishing</b> in Gmail or Outlook, then delete the email.",
    ],
}
LOSS_HELP = ("If money is already lost, call <b>1930</b> (National Cyber Crime Helpline) at once "
             "and file a complaint at cybercrime.gov.in.")


def advice_block(channel: str, spam_p: float) -> None:
    """Show next-step advice for the chosen channel. Static text only; user input is never inserted."""
    tips = CHANNEL_ADVICE.get(channel, CHANNEL_ADVICE["SMS"])
    if spam_p >= SPAM_AT:
        html(f'<div class="label">What to do next ({_html.escape(channel)})</div>')
        html("".join(f'<div class="note">&bull; {t}</div>' for t in tips))
        html(f'<div class="note">{LOSS_HELP}</div>')
    html('<div class="note">This is a prediction from patterns in past messages, not proof. If a message mentions '
         'your bank, an OTP or money, confirm using the official app or number, not the message itself.</div>')


def set_sample(text: str) -> None:
    st.session_state["msg"] = text
    st.session_state["checked"] = False


def analyze(text: str) -> dict:
    p = dict(zip(model.classes_, model.predict_proba([text])[0]))
    row = vectorizer.transform([text])
    vocab = vectorizer.get_feature_names_out()
    words = sorted(((vocab[i], ratio[i]) for i in row.nonzero()[1] if ratio[i] > 0.7 and " " not in vocab[i]),
                   key=lambda x: -x[1])
    signals = [name for name, pat in SIGNALS if re.search(pat, text, re.I)]
    return {"spam": p["spam"], "ham": p["ham"], "words": [w for w, _ in words[:8]], "signals": signals}


# --------------------------------------------------------------------- pages
def page_home() -> None:
    narrow()
    header()
    html("""<div class="hero">
      <span class="tag"><span class="dot"></span>Free &middot; Private &middot; Plain advice</span>
      <h1>Not sure about a message? <span>Check it here.</span></h1>
      <p>Paste it below and get a calm, clear answer with simple next steps.
      This app never saves what you paste.</p>
    </div>
    <div class="trust"><span>&#128274; Nothing is saved</span><span>&#9989; No sign-up</span>
    <span>&#128154; Free to use</span><span>&#128172; Simple, clear advice</span></div>""")

    html('<div class="label">Where did you receive it?</div>')
    channel = st.segmented_control("Channel", CHANNELS, default="SMS", label_visibility="collapsed", key="channel") or "SMS"

    html('<div class="label">Message</div>')
    st.session_state.setdefault("msg", "")
    st.text_area("Message", key="msg", height=170, label_visibility="collapsed",
                 placeholder="Paste the message you want to check...")

    cols = st.columns(len(SAMPLES))
    for col, (name, text) in zip(cols, SAMPLES.items()):
        col.button(name, key=f"s_{name}", on_click=set_sample, args=(text,), width="stretch")

    st.write("")
    if st.button("Check message", type="primary", width="stretch"):
        st.session_state["checked"] = True

    if st.session_state.get("checked"):
        text = st.session_state["msg"].strip()
        if not text:
            st.warning("Paste a message first, then press Check message.")
        else:
            r = analyze(text)
            risk = ("High" if r["spam"] >= 0.9 else "Medium" if r["spam"] >= SPAM_AT else
                    "Unclear" if r["spam"] >= UNSURE_AT else "Low" if r["spam"] >= 0.1 else "Very low")
            if r["spam"] >= SPAM_AT:
                verdict, cls = "Likely fake (spam)", "spam"
                desc = ("This looks like a scam or spam message. You stay safe as long as you don't tap any link, "
                        "call any number or share any details. Here is what to do next.")
            elif r["spam"] >= UNSURE_AT:
                verdict, cls = "Not sure", "unsure"
                desc = ("We can't say for certain. Don't tap links or share details until you confirm with the sender "
                        "through the official app, website or a phone number you already trust.")
            else:
                verdict, cls = "Looks normal", "ham"
                desc = ("Nothing suspicious stands out. As a habit, never share an OTP or PIN with anyone "
                        "who asks for it, even if the message looks real.")
            html(f"""<div class="result {cls}">
              <div class="meta">{_html.escape(channel)} message &middot; Risk: {risk}</div>
              <div class="verdict">{verdict}</div>
              <div class="desc">{desc}</div>
              <div class="bar"><div class="s" style="width:{r['spam']*100:.1f}%"></div><div class="h" style="width:{r['ham']*100:.1f}%"></div></div>
              <div class="bar-l"><span>Looks suspicious {r['spam']:.1%}</span><span>Looks normal {r['ham']:.1%}</span></div>
            </div>""")

            if r["signals"] or r["words"]:
                html('<div class="label">What we noticed</div>')
                chips = "".join(f'<span class="chip">{_html.escape(s)}</span>' for s in r["signals"])
                chips += "".join(f'<span class="chip w">{_html.escape(w)}</span>' for w in r["words"])
                html(f'<div class="chips">{chips}</div>')
                html('<div class="note">Words in blue are strongly linked to spam in the training data. '
                     'The verdict comes from the trained model; the signals are shown for context.</div>')
            advice_block(channel, r["spam"])
            if channel != "SMS":
                html(f'<div class="note">The model was trained on SMS messages, so results for {_html.escape(channel)} '
                     'messages can be less reliable. Treat borderline results with extra care.</div>')

    if FEEDBACK_URL:
        html('<div class="label">Help us improve</div>')
        f1, f2 = st.columns(2)
        f1.link_button("Share a comment or rate us", FEEDBACK_URL, width="stretch")
        f2.link_button("Report a wrong result", FEEDBACK_URL, width="stretch")
        html('<div class="note">Opens a short form. Please do not paste the message itself, '
             'just tell us what went wrong or what you liked.</div>')

    html('<div class="soon-title">Coming soon</div>')
    html("""<div class="soon"><span class="pill">Soon</span>
      <div><b>Company and sender checker</b><br>
      <span>Look up a company, website or sender online to see whether it is genuine.</span></div></div>""")
    html("""<div class="soon" style="margin-top:.8rem"><span class="pill">Soon</span>
      <div><b>Job message scanner</b><br>
      <span>Paste a job offer or recruiter message and see whether it looks genuine or a scam.
      Until then, you can paste it in the box above for a general check.</span></div></div>""")
    acc = M["test_accuracy"]
    html(f'<div class="foot">{acc:.1%} correct on test messages &middot; A prediction, not a guarantee &middot; '
         'Nothing you paste is stored.</div>')


def page_insights() -> None:
    wide()
    header()
    title("Dataset Insights", "The messages the model learned from, after removing duplicates.")
    cols = st.columns(5)
    for c, (a, b, n) in zip(cols, [("Total messages", f"{TOTAL:,}", "Unique"), ("Spam", f"{SPAM_N:,}", ""),
                                   ("Ham", f"{HAM_N:,}", ""), ("Spam share", f"{SPAM_N / TOTAL:.1%}", ""),
                                   ("Ham share", f"{HAM_N / TOTAL:.1%}", "")]):
        c.markdown(kpi(a, b, n), unsafe_allow_html=True)

    section("Class distribution and message length")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Pie(labels=["Ham", "Spam"], values=[HAM_N, SPAM_N], hole=0.62, sort=False,
                               marker=dict(colors=[HAM_C, SPAM_C], line=dict(color="#0B0F19", width=3)),
                               textinfo="percent", textfont=dict(color="#FFFFFF", size=14)))
        fig.update_layout(title="Spam vs ham")
        plot(fig)
    with c2:
        fig = go.Figure()
        for lab, color in (("ham", HAM_C), ("spam", SPAM_C)):
            fig.add_histogram(x=DF.loc[DF["label"] == lab, "message"].str.len(), name=lab.title(), marker_color=color,
                              opacity=.75, histnorm="percent", xbins=dict(start=0, end=400, size=10))
        fig.update_layout(barmode="overlay", title="Message length (characters)")
        fig.update_xaxes(range=[0, 400])
        fig.update_yaxes(title="% of class")
        plot(fig)

    section("Words most associated with spam")
    w = M["top_spam_words"]
    fig = go.Figure(go.Bar(x=list(w.values())[::-1], y=list(w.keys())[::-1], orientation="h",
                           marker=dict(color=list(w.values())[::-1], colorscale=[[0, "#4338CA"], [1, CYAN]])))
    fig.update_xaxes(title="Model weight towards spam")
    plot(fig, 380)

    section("Sample messages")
    st.session_state.setdefault("seed", 7)
    for tab, lab in zip(st.tabs(["Spam", "Ham"]), ("spam", "ham")):
        with tab:
            sample = DF[DF["label"] == lab].sample(6, random_state=st.session_state["seed"])
            st.dataframe(sample[["message"]].rename(columns={"message": f"{lab.title()} messages"}),
                         hide_index=True, width="stretch")
    if st.button("Show different samples"):
        st.session_state["seed"] += 1
        st.rerun()


def page_performance() -> None:
    wide()
    header()
    title("Model Performance", f"Evaluated on {M['test_size']:,} held-out messages the model never trained on "
                               f"({M['uci_test_size']:,} older SMS + {M['modern_test_size']} modern messages).")
    s = REP["spam"]
    cols = st.columns(4)
    for c, (a, b, n) in zip(cols, [("Test accuracy", f"{ACC:.2%}", f"Train: {M['train_accuracy']:.2%}"),
                                   ("Spam precision", f"{s['precision']:.2f}", "Flagged spam that was spam"),
                                   ("Spam recall", f"{s['recall']:.2f}", "Spam that was caught"),
                                   ("Spam F1-score", f"{s['f1-score']:.2f}", "Precision/recall balance")]):
        c.markdown(kpi(a, b, n), unsafe_allow_html=True)

    section("Modern messages: new model vs the old one")
    cols = st.columns(3)
    for c, (a, b, n) in zip(cols, [
            ("New model, modern test", f"{M['modern_test_accuracy']:.1%}", f"{M['modern_test_size']} held-out modern messages"),
            ("Old model, modern test", f"{M['baseline_modern_test_accuracy']:.1%}", "Naive Bayes trained on older SMS only"),
            ("New model, older SMS test", f"{M['uci_test_accuracy']:.1%}", f"Old model: {M['baseline_uci_test_accuracy']:.1%}")]):
        c.markdown(kpi(a, b, n), unsafe_allow_html=True)
    html('<div class="note">The modern test set is small and was written by the project author, so treat these numbers '
         'as a guide, not a guarantee. Real-world accuracy will be lower on scam styles the model has not seen.</div>')

    section("Confusion matrix and classification report")
    c1, c2 = st.columns(2)
    cm = M["confusion_matrix"]
    with c1:
        labels = ["Ham", "Spam"]
        fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#111827"], [.5, "#4338CA"], [1, CYAN]],
                                   text=cm, texttemplate="%{text}", textfont=dict(size=22, color="white"), showscale=False,
                                   hovertemplate="Actual %{y}, predicted %{x}: %{z}<extra></extra>"))
        fig.update_xaxes(title="Predicted")
        fig.update_yaxes(title="Actual", autorange="reversed")
        plot(fig, 360)
    with c2:
        rows = [{"Class": n, "Precision": REP[k]["precision"], "Recall": REP[k]["recall"],
                 "F1-score": REP[k]["f1-score"], "Support": int(REP[k]["support"])}
                for k, n in (("ham", "Ham"), ("spam", "Spam"), ("macro avg", "Macro avg"), ("weighted avg", "Weighted avg"))]
        st.dataframe(pd.DataFrame(rows).style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}"}),
                     hide_index=True, width="stretch")
        st.caption(f"Overall accuracy: {ACC:.4f}")

    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    section("What this means")
    html(f"""<div class="card"><ul>
      <li>The model classified <b style="color:#F3F4F6">{ACC:.1%}</b> of unseen messages correctly.</li>
      <li>It caught <b style="color:#F3F4F6">{tp} of {tp + fn}</b> spam messages (recall {s['recall']:.0%}) and missed {fn}.</li>
      <li>Only <b style="color:#F3F4F6">{fp}</b> of {tn + fp} legitimate messages were wrongly flagged as spam, so genuine texts are rarely blocked.</li>
      <li>Training accuracy is {M['train_accuracy']:.1%} against {ACC:.1%} on unseen messages, so it learns the patterns rather than only memorising.</li>
    </ul></div>""")


nav = st.navigation([
    st.Page(page_home, title="Home", icon=":material/home:", default=True),
    st.Page(page_insights, title="Dataset Insights", icon=":material/insights:", url_path="insights"),
    st.Page(page_performance, title="Model Performance", icon=":material/speed:", url_path="performance"),
], position="top")
nav.run()
