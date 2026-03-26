# =============================================================================
# VIT BHOPAL — AI Course BYOP: Social Media Recommendation Engine
# File: app.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="VIT Connect",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CSS
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:      #07080f;
    --bg2:     #0c0e1a;
    --surface: #111422;
    --surf2:   #171a2e;
    --border:  #1e2240;
    --bord2:   #252a4a;
    --accent:  #4f8ef7;
    --acc2:    #7c5cfc;
    --green:   #22d3a0;
    --red:     #f75f7a;
    --yellow:  #fbbf24;
    --pink:    #f472b6;
    --text:    #e2e8ff;
    --muted:   #6b7499;
}

html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif !important;
    background: var(--bg) !important;
    color: var(--text) !important;
}
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--bord2); border-radius: 3px; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 3rem 2rem !important; max-width: 100% !important; }

/* sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}

/* top rainbow bar */
.top-bar {
    width: 100%; height: 3px;
    background: linear-gradient(90deg,#4f8ef7,#7c5cfc,#f472b6,#22d3a0,#4f8ef7);
    background-size: 300% 100%;
    animation: gradflow 4s linear infinite;
}
@keyframes gradflow { to { background-position: 300% 50%; } }

/* hero */
.hero-title {
    font-size: 40px; font-weight: 900; letter-spacing: -1px;
    background: linear-gradient(135deg,#4f8ef7,#7c5cfc,#f472b6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    line-height: 1.1; padding-top: 24px;
}
.hero-sub { font-size:14px; color:var(--muted); margin-top:6px; }
.live-badge {
    display:inline-flex; align-items:center; gap:6px;
    background:linear-gradient(135deg,#4f8ef712,#7c5cfc12);
    border:1px solid #4f8ef755; border-radius:20px;
    padding:4px 14px; font-size:12px; color:#7cb3ff;
    font-family:'JetBrains Mono',monospace; margin-top:10px;
    animation: pulse-b 2s ease-in-out infinite;
}
@keyframes pulse-b {
    0%,100% { border-color:#4f8ef755; }
    50%      { border-color:#4f8ef7cc; box-shadow:0 0 14px #4f8ef733; }
}
.live-dot { width:7px;height:7px;border-radius:50%;background:#22d3a0;
            animation:blink 1.5s infinite; display:inline-block; }
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:.3} }

/* stats ribbon */
.stats-ribbon { display:flex; gap:12px; margin:18px 0 20px; flex-wrap:wrap; }
.stat-pill {
    display:flex; align-items:center; gap:10px;
    background:var(--surface); border:1px solid var(--border);
    border-radius:14px; padding:12px 20px;
    transition:all .25s; cursor:default;
}
.stat-pill:hover {
    border-color:var(--accent); transform:translateY(-3px);
    box-shadow:0 10px 30px rgba(79,142,247,.18);
}
.stat-pill .snum {
    font-size:22px; font-weight:800;
    font-family:'JetBrains Mono',monospace;
    background:linear-gradient(135deg,#4f8ef7,#7c5cfc);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.stat-pill .slabel { font-size:11px; color:var(--muted); margin-top:1px; }

/* POST CARD */
.post-card {
    background: var(--surface);
    border-radius: 18px;
    padding: 22px 24px 18px;
    margin-bottom: 6px;
    position: relative;
    overflow: hidden;
    transition: transform .22s, box-shadow .22s, border-color .22s;
    animation: fadeUp .35s ease both;
    border-left: 3px solid var(--card-color, #4f8ef7);
    border-top: 1px solid var(--border);
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
}
.post-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 48px rgba(0,0,0,.5), 0 0 0 1px var(--card-color,#4f8ef7)33;
}
@keyframes fadeUp {
    from { opacity:0; transform:translateY(14px); }
    to   { opacity:1; transform:translateY(0); }
}

/* card colour variants */
.cc-clubs   { --card-color:#7c5cfc; }
.cc-exams   { --card-color:#f75f7a; }
.cc-canteen { --card-color:#22d3a0; }
.cc-events  { --card-color:#fbbf24; }
.cc-hostel  { --card-color:#29b6f6; }

/* match badge */
.mbadge {
    position:absolute; top:18px; right:18px;
    font-family:'JetBrains Mono',monospace; font-size:11px;
    padding:4px 12px; border-radius:20px;
    background:linear-gradient(135deg,#4f8ef712,#7c5cfc12);
    border:1px solid #4f8ef744; color:#7cb3ff;
}
.mbadge.hot {
    background:linear-gradient(135deg,#22d3a018,#4f8ef718);
    border-color:#22d3a066; color:#4de8c0;
    animation:glow-g 2s ease-in-out infinite;
}
@keyframes glow-g {
    0%,100% { box-shadow:0 0 0 #22d3a000; }
    50%      { box-shadow:0 0 14px #22d3a055; }
}

/* category badge */
.cbadge {
    display:inline-flex; align-items:center; gap:5px;
    font-size:10px; font-weight:700; letter-spacing:1.2px;
    text-transform:uppercase; padding:4px 12px;
    border-radius:20px; margin-bottom:10px;
}
.cb-clubs   { background:#7c5cfc18; color:#a78fff; border:1px solid #7c5cfc44; }
.cb-exams   { background:#f75f7a18; color:#ff8fa0; border:1px solid #f75f7a44; }
.cb-canteen { background:#22d3a018; color:#4de8c0; border:1px solid #22d3a044; }
.cb-events  { background:#fbbf2418; color:#fcd56a; border:1px solid #fbbf2444; }
.cb-hostel  { background:#29b6f618; color:#60d0f8; border:1px solid #29b6f644; }

.post-title {
    font-size:17px; font-weight:700; color:var(--text);
    margin-bottom:8px; line-height:1.35; padding-right:100px;
}
.post-body  { font-size:14px; color:var(--muted); line-height:1.7; margin-bottom:12px; }
.post-meta  { font-size:12px; color:#3d4560; display:flex; gap:14px; flex-wrap:wrap; }

/* divider between card and buttons */
.card-divider { height:1px; background:var(--border); margin-bottom:10px; }

/* sidebar */
.sb-brand {
    background:linear-gradient(135deg,var(--surface),var(--surf2));
    border-bottom:1px solid var(--border);
    padding:20px 18px 14px;
}
.sb-brand-name {
    font-size:22px; font-weight:800;
    background:linear-gradient(135deg,#4f8ef7,#7c5cfc);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.sb-brand-tag { font-size:11px; color:var(--muted); font-family:'JetBrains Mono',monospace; margin-top:2px; }

.sb-sec { font-size:10px; font-weight:700; letter-spacing:1.5px;
          text-transform:uppercase; color:var(--muted); margin:16px 0 8px 2px; }

.sb-metric {
    background:var(--surf2); border:1px solid var(--border);
    border-radius:12px; padding:12px 14px;
    display:flex; align-items:center; gap:12px;
    margin-bottom:8px; transition:all .2s;
}
.sb-metric:hover { border-color:var(--accent); transform:translateX(3px); }
.sb-metric-val   { font-size:22px; font-weight:800; font-family:'JetBrains Mono',monospace; }
.sb-metric-label { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.8px; }

.int-cloud { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
.int-tag {
    font-size:11px; padding:3px 11px; border-radius:20px;
    background:linear-gradient(135deg,#4f8ef712,#7c5cfc12);
    border:1px solid #4f8ef733; color:#7cb3ff;
    font-family:'JetBrains Mono',monospace; transition:all .2s;
}

.hiw-step { display:flex; align-items:flex-start; gap:10px; padding:9px 0; border-bottom:1px solid var(--border); }
.hiw-step:last-child { border-bottom:none; }
.hiw-num {
    width:22px; height:22px; border-radius:50%; flex-shrink:0;
    background:linear-gradient(135deg,#4f8ef7,#7c5cfc);
    display:flex; align-items:center; justify-content:center;
    font-size:11px; font-weight:800; color:#fff; margin-top:1px;
}
.hiw-text { font-size:12px; color:var(--muted); line-height:1.5; }

/* button overrides */
.stButton > button {
    font-family:'Outfit',sans-serif !important;
    font-weight:600 !important; font-size:13px !important;
    border-radius:10px !important; padding:6px 18px !important;
    transition:all .2s !important;
}
div[data-testid="stSelectbox"] > div > div {
    background:var(--surf2) !important;
    border:1px solid var(--bord2) !important;
    border-radius:12px !important;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA
# =============================================================================
POSTS_DATA = [
    {"id":0,  "title":"Coding Club Hackathon This Weekend!",
     "body":"Join us for a 24-hour hackathon focused on AI and machine learning projects. Open to all branches. Prizes worth ₹50,000!",
     "category":"Clubs","author":"TechXcel Club","likes":142,"timestamp":"2h ago","emoji":"💻"},
    {"id":1,  "title":"Photography Club: Golden Hour Walk",
     "body":"Bring your cameras and phones. We walk the campus at sunset to capture architecture and nature. Beginners welcome!",
     "category":"Clubs","author":"PixelVIT Club","likes":87,"timestamp":"4h ago","emoji":"📸"},
    {"id":2,  "title":"Robotics Club Recruitment Open",
     "body":"We are building an autonomous rover for the national competition. Looking for members with interest in embedded systems, CAD, and AI.",
     "category":"Clubs","author":"RoboVIT","likes":203,"timestamp":"6h ago","emoji":"🤖"},
    {"id":3,  "title":"Literary Club: Creative Writing Workshop",
     "body":"Explore short fiction, poetry, and screenwriting in a free Saturday workshop. Get feedback from published authors.",
     "category":"Clubs","author":"VIT Quill","likes":55,"timestamp":"1d ago","emoji":"✍️"},
    {"id":4,  "title":"Music Club Open Mic Night — Register Now",
     "body":"Singers, guitarists, beatboxers — the stage is yours. Open mic at VIT Amphitheatre this Friday, 6 PM.",
     "category":"Clubs","author":"Resonance Music Club","likes":175,"timestamp":"1d ago","emoji":"🎵"},
    {"id":5,  "title":"CAT 2025 Preparation Study Group Forming",
     "body":"Looking for serious CAT aspirants to form a study group. Will cover quant, verbal, and DI sections together.",
     "category":"Exams","author":"MBA Aspirants VIT","likes":94,"timestamp":"3h ago","emoji":"📊"},
    {"id":6,  "title":"GATE CS Tips: 98 Percentile Resources",
     "body":"Sharing my complete GATE CS study plan, notes, and YouTube playlists. DM for the Google Drive link.",
     "category":"Exams","author":"Priya K.","likes":512,"timestamp":"5h ago","emoji":"🏆"},
    {"id":7,  "title":"Mid-Semester Exam Schedule Released",
     "body":"The official mid-semester exam timetable has been posted on the ERP portal. Check your hall ticket and room number.",
     "category":"Exams","author":"Academic Office","likes":310,"timestamp":"2h ago","emoji":"📅"},
    {"id":8,  "title":"Data Structures Lab Internal Assessment Tips",
     "body":"Faculty confirmed the internal will cover linked lists, trees, and graphs. Practice LeetCode easy-medium problems.",
     "category":"Exams","author":"CS Study Circle","likes":188,"timestamp":"7h ago","emoji":"🌳"},
    {"id":9,  "title":"Mathematics III Formula Sheet — Shared",
     "body":"Compiled a concise formula sheet for Transforms, PDE, and Statistics. Useful for the upcoming unit test.",
     "category":"Exams","author":"Arjun M.","likes":270,"timestamp":"1d ago","emoji":"📐"},
    {"id":10, "title":"New South Indian Corner in Block-C Canteen",
     "body":"Freshly made dosas, idlis, and sambar now available from 7 AM. The filter coffee is absolutely worth it!",
     "category":"Canteen","author":"Food Explorers VIT","likes":432,"timestamp":"1h ago","emoji":"🥞"},
    {"id":11, "title":"Best Budget Meals Under ₹60 on Campus",
     "body":"Ranked the cheapest filling meals: rajma-rice at Main Mess (₹40), egg roll near Gate 2 (₹50), maggi stall (₹30).",
     "category":"Canteen","author":"Broke Foodie","likes":667,"timestamp":"3h ago","emoji":"🍱"},
    {"id":12, "title":"Late Night Snacks: Stalls Open After 10 PM",
     "body":"For those coding sessions that stretch past midnight — the chai stall near Hostel Block 7 now stays open till 1 AM.",
     "category":"Canteen","author":"Night Owls VIT","likes":389,"timestamp":"5h ago","emoji":"🌙"},
    {"id":13, "title":"Petition: Add Vegan Options to Main Mess",
     "body":"We have 200 signatures. If you support adding a dedicated vegan food station, sign and share before Friday.",
     "category":"Canteen","author":"VIT Green Society","likes":118,"timestamp":"2d ago","emoji":"🌱"},
    {"id":14, "title":"Food Fest 2025: Street Food from 15 States",
     "body":"The annual Food Fest is back! Stalls from all over India, cooking competitions, and a celebrity chef demo.",
     "category":"Canteen","author":"Cultural Committee","likes":540,"timestamp":"6h ago","emoji":"🎪"},
    {"id":15, "title":"IEEE Student Chapter: AI/ML Guest Lecture Series",
     "body":"Industry experts from Google and Microsoft visit campus next week for a three-day lecture series on applied AI.",
     "category":"Events","author":"IEEE VIT Bhopal","likes":298,"timestamp":"4h ago","emoji":"🎤"},
    {"id":16, "title":"Sports Day: Registrations Close Tomorrow",
     "body":"Events include cricket, football, badminton, chess, and athletics. Register on ERP. Free energy drinks for participants!",
     "category":"Events","author":"Sports Council","likes":221,"timestamp":"8h ago","emoji":"🏅"},
    {"id":17, "title":"Hostel Maintenance: Hot Water Schedule Changed",
     "body":"Hot water is now available 5:30–7:30 AM and 8–10 PM due to the solar heater upgrade. Plan accordingly.",
     "category":"Hostel","author":"Hostel Admin","likes":156,"timestamp":"9h ago","emoji":"🚿"},
    {"id":18, "title":"Room Swap Forum — Post Your Requests Here",
     "body":"Looking for a room swap to be closer to your branch block? Drop your current room and requirement in the comments.",
     "category":"Hostel","author":"Hostel Council","likes":73,"timestamp":"1d ago","emoji":"🔄"},
    {"id":19, "title":"Study Room in Block-A Now Open 24/7",
     "body":"The air-conditioned study room in Block-A hostel is now open round the clock. Bring your ID card for entry.",
     "category":"Hostel","author":"Hostel Admin","likes":345,"timestamp":"10h ago","emoji":"📚"},
]

df_posts = pd.DataFrame(POSTS_DATA)
df_posts["text_features"] = df_posts["title"] + " " + df_posts["body"] + " " + df_posts["category"]

CAT_CONFIG = {
    "Clubs":   {"icon":"🎭","card_class":"cc-clubs",  "badge_class":"cb-clubs"},
    "Exams":   {"icon":"📝","card_class":"cc-exams",  "badge_class":"cb-exams"},
    "Canteen": {"icon":"🍽️","card_class":"cc-canteen","badge_class":"cb-canteen"},
    "Events":  {"icon":"🎉","card_class":"cc-events", "badge_class":"cb-events"},
    "Hostel":  {"icon":"🏠","card_class":"cc-hostel", "badge_class":"cb-hostel"},
}
CAT_ICONS = {"All":"✨","Clubs":"🎭","Exams":"📝","Canteen":"🍽️","Events":"🎉","Hostel":"🏠"}


# =============================================================================
# TF-IDF
# =============================================================================
@st.cache_resource
def build_tfidf_matrix(texts):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2))
    mat = vec.fit_transform(texts)
    return vec, mat

vectorizer, tfidf_matrix = build_tfidf_matrix(df_posts["text_features"].tolist())


# =============================================================================
# Agent
# =============================================================================
class RecommendationAgent:
    def __init__(self, n):
        self.user_profile = np.zeros(n)
        self.liked_ids    = set()
        self.disliked_ids = set()
        self.scores       = {}

    def like_post(self, pid, vec):
        self.liked_ids.add(pid)
        self.user_profile += vec.toarray().flatten()

    def dislike_post(self, pid):
        self.disliked_ids.add(pid)

    def rank_feed(self, mat, ids):
        if np.linalg.norm(self.user_profile) == 0:
            return {pid: 0.0 for pid in ids}
        sims = cosine_similarity(self.user_profile.reshape(1,-1), mat)[0]
        return {pid: float(sims[pid]) for pid in ids}

    def get_sorted_feed(self, df, mat):
        vis = df[~df["id"].isin(self.disliked_ids)].copy()
        self.scores = self.rank_feed(mat, vis["id"].tolist())
        vis["relevance"] = vis["id"].map(self.scores)
        return vis.sort_values("relevance", ascending=False).reset_index(drop=True)


# =============================================================================
# Session state
# =============================================================================
if "agent" not in st.session_state:
    st.session_state.agent = RecommendationAgent(tfidf_matrix.shape[1])
if "fv" not in st.session_state:
    st.session_state.fv = 0

agent = st.session_state.agent


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("""
    <div class='sb-brand'>
        <div class='sb-brand-name'>VIT Connect</div>
        <div class='sb-brand-tag'>AI-Powered Feed · VIT Bhopal</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown("<div style='padding:14px 18px 0'>", unsafe_allow_html=True)

        st.markdown("<div class='sb-sec'>Your Activity</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='sb-metric'>
            <span style='font-size:22px'>❤️</span>
            <div>
                <div class='sb-metric-val' style='color:#f472b6'>{len(agent.liked_ids)}</div>
                <div class='sb-metric-label'>Posts Liked</div>
            </div>
        </div>
        <div class='sb-metric'>
            <span style='font-size:22px'>🚫</span>
            <div>
                <div class='sb-metric-val' style='color:#f75f7a'>{len(agent.disliked_ids)}</div>
                <div class='sb-metric-label'>Posts Hidden</div>
            </div>
        </div>
        <div class='sb-metric'>
            <span style='font-size:22px'>🎯</span>
            <div>
                <div class='sb-metric-val' style='color:#22d3a0'>{20 - len(agent.disliked_ids)}</div>
                <div class='sb-metric-label'>Posts Visible</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='sb-sec'>Learned Interests</div>", unsafe_allow_html=True)
        if np.linalg.norm(agent.user_profile) > 0:
            fn   = vectorizer.get_feature_names_out()
            idxs = agent.user_profile.argsort()[::-1][:15]
            kws  = [fn[i] for i in idxs if agent.user_profile[i] > 0]
            html = "<div class='int-cloud'>" + "".join(f"<span class='int-tag'>{k}</span>" for k in kws) + "</div>"
            st.markdown(html, unsafe_allow_html=True)
            st.markdown("<p style='font-size:11px;color:#404870;margin-top:6px;font-family:JetBrains Mono,monospace'>via TF-IDF vectorisation</p>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='background:var(--surf2);border:1px dashed var(--bord2);border-radius:12px;
                        padding:14px;text-align:center;color:var(--muted);font-size:13px;'>
                👆 Like posts to build your AI profile
            </div>""", unsafe_allow_html=True)

        st.markdown("<div class='sb-sec'>How It Works</div>", unsafe_allow_html=True)
        st.markdown("""
        <div>
            <div class='hiw-step'><div class='hiw-num'>1</div><div class='hiw-text'>Posts converted to TF-IDF vectors capturing keyword importance</div></div>
            <div class='hiw-step'><div class='hiw-num'>2</div><div class='hiw-text'>Liking a post adds its vector to your interest profile</div></div>
            <div class='hiw-step'><div class='hiw-num'>3</div><div class='hiw-text'>Cosine similarity ranks all posts vs your profile in real-time</div></div>
            <div class='hiw-step'><div class='hiw-num'>4</div><div class='hiw-text'>Higher match % = more relevant to your interests</div></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Reset My Profile", use_container_width=True):
            st.session_state.agent = RecommendationAgent(tfidf_matrix.shape[1])
            st.session_state.fv += 1
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MAIN FEED
# =============================================================================
st.markdown("<div class='top-bar'></div>", unsafe_allow_html=True)

st.markdown("""
<div class='hero-title'>VIT Connect 🎓</div>
<div class='hero-sub'>Your personalised campus social feed, powered by AI</div>
<div class='live-badge'><span class='live-dot'></span>Content-Based Filtering · TF-IDF + Cosine Similarity · Live</div>
""", unsafe_allow_html=True)

# Stats ribbon
n_visible  = 20 - len(agent.disliked_ids)
n_liked    = len(agent.liked_ids)
prof_pct   = min(int((n_liked / 5) * 100), 100)
top_score  = max(agent.scores.values()) * 100 if agent.scores else 0

st.markdown(f"""
<div class='stats-ribbon'>
    <div class='stat-pill'><span style='font-size:20px'>📰</span><div><div class='snum'>{n_visible}</div><div class='slabel'>Posts in Feed</div></div></div>
    <div class='stat-pill'><span style='font-size:20px'>❤️</span><div><div class='snum'>{n_liked}</div><div class='slabel'>Liked</div></div></div>
    <div class='stat-pill'><span style='font-size:20px'>🧠</span><div><div class='snum'>{prof_pct}%</div><div class='slabel'>Profile Strength</div></div></div>
    <div class='stat-pill'><span style='font-size:20px'>🎯</span><div><div class='snum'>{top_score:.0f}%</div><div class='slabel'>Top Match</div></div></div>
</div>
""", unsafe_allow_html=True)

# Filter & sort controls
fc, sc = st.columns([3, 1])
with fc:
    active_cat = st.selectbox("Category", ["All","Clubs","Exams","Canteen","Events","Hostel"],
                              format_func=lambda x: f"{CAT_ICONS[x]}  {x}",
                              label_visibility="collapsed")
with sc:
    sort_mode = st.selectbox("Sort", ["🎯 Relevance","❤️ Most Liked","🕐 Recent"],
                             label_visibility="collapsed")

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# Get feed
ranked_df = agent.get_sorted_feed(df_posts, tfidf_matrix)
if "Most Liked" in sort_mode:
    ranked_df = ranked_df.sort_values("likes", ascending=False).reset_index(drop=True)
if active_cat != "All":
    ranked_df = ranked_df[ranked_df["category"] == active_cat].reset_index(drop=True)

if ranked_df.empty:
    st.markdown("""
    <div style='text-align:center;padding:60px 20px;color:var(--muted)'>
        <div style='font-size:48px;margin-bottom:16px'>🌌</div>
        <div style='font-size:18px;color:var(--text);margin-bottom:8px'>No posts here</div>
        <div style='font-size:14px'>Try a different category or reset your profile</div>
    </div>""", unsafe_allow_html=True)
    st.stop()

# =============================================================================
# RENDER POSTS
# =============================================================================
for idx, row in ranked_df.iterrows():
    pid      = int(row["id"])
    score    = agent.scores.get(pid, 0.0)
    cfg      = CAT_CONFIG.get(row["category"], CAT_CONFIG["Clubs"])
    is_liked = pid in agent.liked_ids
    pct      = score * 100

    if pct >= 60:
        badge_html = f"<span class='mbadge hot'>🔥 {pct:.0f}% match</span>"
    elif pct > 0:
        badge_html = f"<span class='mbadge'>⚡ {pct:.0f}% match</span>"
    else:
        badge_html = "<span class='mbadge'>✨ New</span>"

    heart = "❤️ " if is_liked else ""

    # Render card HTML
    st.markdown(f"""
<div class='post-card {cfg["card_class"]}' style='animation-delay:{idx*0.04}s'>
    {badge_html}
    <div class='cbadge {cfg["badge_class"]}'>{cfg["icon"]} {row["category"]}</div>
    <div class='post-title'>{heart}{row["emoji"]} {row["title"]}</div>
    <div class='post-body'>{row["body"]}</div>
    <div class='post-meta'>
        <span>✍️ {row["author"]}</span>
        <span>🕐 {row["timestamp"]}</span>
        <span>👍 {row["likes"]:,} likes</span>
    </div>
</div>
""", unsafe_allow_html=True)

    # Action buttons (native Streamlit — always renders correctly)
    b1, b2, b3 = st.columns([1.1, 1.7, 5])
    with b1:
        if is_liked:
            st.markdown("""
            <div style='background:linear-gradient(135deg,#f472b618,#f75f7a18);
                        border:1px solid #f472b655;border-radius:10px;
                        padding:7px 16px;font-size:13px;font-weight:600;
                        color:#f472b6;text-align:center;cursor:default;'>
                ❤️ Liked
            </div>""", unsafe_allow_html=True)
        else:
            if st.button("🤍 Like", key=f"L{pid}_{st.session_state.fv}"):
                agent.like_post(pid, tfidf_matrix[pid])
                st.session_state.fv += 1
                st.rerun()
    with b2:
        if st.button("👎 Not Interested", key=f"D{pid}_{st.session_state.fv}"):
            agent.dislike_post(pid)
            st.session_state.fv += 1
            st.rerun()

    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style='margin-top:48px;padding-top:20px;border-top:1px solid #1e2240;
            text-align:center;color:#252a45;font-size:12px;
            font-family:JetBrains Mono,monospace;'>
    VIT Bhopal · AI Course BYOP · TF-IDF + Cosine Similarity
</div>""", unsafe_allow_html=True)