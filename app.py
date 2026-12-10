import re
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

st.set_page_config(
    page_title="SafeText — SMS & Email Safety Checker",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
        /* Fresh bright light background with subtle neon cyan/mint/lavender glow */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(120deg, #ecfeff 0%, #f0f9ff 42%, #f5f3ff 76%, #f0fdf4 100%);
            color: #0f172a;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        /* Crisp light-neon sidebar with dark readable text */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #e0f7fa 0%, #ede9fe 55%, #ecfdf5 100%);
            border-right: 2px solid #67e8f9;
        }

        [data-testid="stSidebar"] * {
            color: #0f172a !important;
        }

        /* Bright neon-cyan to electric-violet banner */
        .safetext-banner {
            background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 52%, #8b5cf6 100%);
            color: #ffffff;
            padding: 20px 24px;
            border-radius: 16px;
            margin-bottom: 16px;
            box-shadow: 0 8px 20px rgba(6, 182, 212, 0.22);
        }

        .safetext-banner h1 {
            margin: 0 0 6px 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: #ffffff !important;
        }

        .safetext-banner p {
            margin: 0;
            font-size: 1rem;
            color: #f0f9ff !important;
        }

        .field-title {
            font-weight: 700;
            font-size: 1rem;
            color: #0f172a;
            margin-top: 10px;
            margin-bottom: 6px;
        }

        /* Bright buttons with crisp dark/white contrast */
        .stButton > button {
            background: linear-gradient(90deg, #e0f2fe 0%, #cffafe 100%);
            color: #0f172a !important;
            border: 1.5px solid #22d3ee;
            border-radius: 10px;
            font-weight: 700;
            padding: 0.45rem 0.9rem;
            box-shadow: 0 2px 8px rgba(34, 211, 238, 0.18);
        }

        .stButton > button:hover {
            background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 100%);
            color: #ffffff !important;
            border-color: #0284c7;
        }

        /* Ensure text area and selectbox stay bright and easy to read */
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1.5px solid #38bdf8 !important;
            border-radius: 10px !important;
        }

        div[data-baseweb="textarea"] textarea {
            background-color: #ffffff !important;
            color: #0f172a !important;
            font-size: 1rem !important;
        }

        div[data-baseweb="select"] span {
            color: #0f172a !important;
            font-weight: 600 !important;
        }

        /* Clean white card with bright neon border */
        .bright-card {
            background-color: #ffffff;
            border: 1.5px solid #a5f3fc;
            border-radius: 14px;
            padding: 16px 20px;
            margin-top: 14px;
            box-shadow: 0 4px 14px rgba(14, 165, 233, 0.08);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_KEYWORDS = [
    "urgent",
    "verify",
    "account",
    "suspend",
    "suspended",
    "prize",
    "won",
    "winner",
    "free",
    "claim",
    "click",
    "bank",
    "otp",
    "pin",
    "password",
    "reward",
    "gift",
    "limited",
    "offer",
    "expire",
    "blocked",
    "transfer",
]

SAMPLES = {
    "Safe Sample": "Hey bro, are we still meeting at the library at 5 PM for our study group?",
    "Bank Scam": "URGENT: Your bank account will be suspended today. Verify now at http://secure-bank-check.xyz",
    "Prize Scam": "Congratulations! You won a FREE iPhone reward. Claim your prize now: bit.ly/win-gift-99",
}


def extract_signals(text: str) -> dict:
    urls = re.findall(
        r"(?:https?://\S+|www\.\S+|\b[a-zA-Z0-9.-]+\.(?:xyz|top|click|tk|ml|ga|cf|gq|zip|link)\b)",
        text.lower(),
    )
    words = re.findall(r"\b\w+\b", text)
    found_keywords = sorted(
        {kw for kw in RISK_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", text.lower())}
    )
    return {
        "links": urls,
        "link_count": len(urls),
        "word_count": len(words),
        "keywords": found_keywords,
    }


def predict_probability(model, X_vec):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_vec)[0]
        return float(probs[0] * 100), float(probs[1] * 100)
    score = float(model.decision_function(X_vec)[0])
    spam_prob = 100.0 / (1.0 + (2.718281828 ** (-score)))
    return float(100.0 - spam_prob), spam_prob


@st.cache_data
def load_dataset():
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]].dropna()
    df.columns = ["label", "text"]
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].copy()
    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear SVM": LinearSVC(random_state=42),
        "SGD Classifier": SGDClassifier(loss="log_loss", random_state=42),
    }

    trained = {}
    rows = []

    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds) * 100
        trained[name] = clf
        rows.append(
            {
                "Model": name,
                "Type": "Classical ML",
                "Accuracy (%)": round(acc, 2),
            }
        )

    comp_df = (
        pd.DataFrame(rows)
        .sort_values(by="Accuracy (%)", ascending=False)
        .reset_index(drop=True)
    )
    best_model = comp_df.loc[0, "Model"]
    return vectorizer, trained, comp_df, best_model


def draw_comparison_chart(comp_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")
    bars = ax.barh(
        comp_df["Model"][::-1],
        comp_df["Accuracy (%)"][::-1],
        color="#06b6d4",
        edgecolor="#0284c7",
    )
    ax.set_xlabel("Accuracy (%)", color="#0f172a")
    ax.set_title("Model Accuracy Comparison", color="#0f172a", fontweight="bold")
    ax.tick_params(colors="#0f172a")
    ax.set_xlim(90, 100.5)
    ax.grid(axis="x", linestyle="--", alpha=0.5, color="#94a3b8")
    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            fontsize=9,
            color="#0f172a",
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def draw_score_chart(safe_pct: float, spam_pct: float, model_name: str):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")
    labels = ["Safe (Normal)", "Scam / Spam"]
    values = [safe_pct, spam_pct]
    colors = ["#10b981", "#f43f5e"]
    bars = ax.bar(labels, values, color=colors, width=0.48)
    ax.set_ylabel("Score (%)", color="#0f172a")
    ax.set_title(f"Safety Score — {model_name}", color="#0f172a", fontweight="bold")
    ax.tick_params(colors="#0f172a")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.5, color="#94a3b8")
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#0f172a",
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


if "message_input" not in st.session_state:
    st.session_state.message_input = ""

if "selected_model" not in st.session_state:
    st.session_state.selected_model = "Multinomial Naive Bayes"

df = load_dataset()
vectorizer, trained_models, comp_df, best_model_name = train_models(df)
top_accuracy = float(comp_df.loc[0, "Accuracy (%)"])

# Sidebar with clear bright-neon styling
with st.sidebar:
    st.markdown("## 🛡️ SafeText")
    st.write("Simple & clear safety check for texts, emails, and links.")
    st.divider()

    st.write("**Top Model Accuracy**")
    st.markdown(f"# {top_accuracy:.2f}%")
    st.write(f"**Best Model:** {best_model_name}")
    st.write("**Models Included:** 4 ML Models")
    st.caption(
        "Fast classical ML models run live here for instant results; CNN and Transformers are heavier neural models."
    )

    st.divider()
    st.markdown("### 🚫 What to Avoid")
    st.markdown(
        "* **Unknown Links:** Avoid clicking links from strangers or unexpected messages.\n"
        "* **Sharing OTPs & PINs:** Never share one-time codes, PINs, passwords, or bank details.\n"
        "* **Fake Prize & Urgency Traps:** Be careful with messages claiming instant rewards or urgent account blocks.\n"
        "* **Unexpected Money Requests:** Do not send money or gift cards based on sudden texts.\n"
        "* **Suspicious Files or Logins:** Avoid downloading unknown files or logging in through random links."
    )

# Bright Hero Banner
st.markdown(
    """
    <div class="safetext-banner">
        <h1>🛡️ SafeText — SMS & Email Safety Checker</h1>
        <p>Paste any SMS, email, or link below to quickly check whether it looks safe or like a scam.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Mode & Model Selection
st.markdown('<div class="field-title">Choose Check Option & Model</div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.2, 1.3])
with c1:
    check_mode = st.radio(
        "Choose Check Option",
        options=["Quick Check", "Check + Score Graph & Signals"],
        horizontal=True,
    )
with c2:
    selected_model = st.selectbox(
        "Select Model to Run Check",
        options=list(trained_models.keys()),
        index=list(trained_models.keys()).index(st.session_state.selected_model),
        key="selected_model",
    )

# Sample buttons
st.markdown('<div class="field-title">Try a Sample Message</div>', unsafe_allow_html=True)
s1, s2, s3, s4 = st.columns(4)
with s1:
    if st.button("🟢 Safe Sample", use_container_width=True):
        st.session_state.message_input = SAMPLES["Safe Sample"]
with s2:
    if st.button("🔴 Bank Scam", use_container_width=True):
        st.session_state.message_input = SAMPLES["Bank Scam"]
with s3:
    if st.button("🟡 Prize Scam", use_container_width=True):
        st.session_state.message_input = SAMPLES["Prize Scam"]
with s4:
    if st.button("✖ Clear", use_container_width=True):
        st.session_state.message_input = ""

# Text Input
st.markdown('<div class="field-title">Paste or Type Message Here</div>', unsafe_allow_html=True)
st.text_area(
    "Paste or Type Message Here",
    key="message_input",
    height=130,
    placeholder="Type or paste an SMS, email, or link here...",
    label_visibility="collapsed",
)

# Check button
if st.button("🔍 Check Message", use_container_width=True):
    msg = st.session_state.message_input.strip()
    if not msg:
        st.warning("Please enter or choose a sample message first.")
    else:
        active_clf = trained_models[selected_model]
        X_input = vectorizer.transform([msg])
        pred_label = int(active_clf.predict(X_input)[0])
        safe_pct, spam_pct = predict_probability(active_clf, X_input)
        signals = extract_signals(msg)

        st.markdown('<div class="bright-card">', unsafe_allow_html=True)
        if pred_label == 1:
            st.error(
                f"⚠️ **Warning ({selected_model}):** This message looks like **Scam / Spam** "
                f"({spam_pct:.1f}% risk score). Avoid clicking links or sharing personal info."
            )
        else:
            st.success(
                f"✅ **Looks Safe ({selected_model}):** This message appears **Safe** "
                f"({safe_pct:.1f}% safe score). Still stay careful with unknown links."
            )

        if check_mode == "Check + Score Graph & Signals":
            g_col, sig_col = st.columns([1.2, 1])
            with g_col:
                st.pyplot(draw_score_chart(safe_pct, spam_pct, selected_model), clear_figure=True)
            with sig_col:
                st.markdown("**Simple Safety Signals**")
                st.write(f"- **Words in message:** {signals['word_count']}")
                st.write(f"- **Links found:** {signals['link_count']}")
                if signals["links"]:
                    st.write(f"- **Detected links:** `{', '.join(signals['links'])}`")
                st.write(
                    f"- **Risk words found:** `{', '.join(signals['keywords'])}`"
                    if signals["keywords"]
                    else "- **Risk words found:** None"
                )
        st.markdown("</div>", unsafe_allow_html=True)

# Model Comparison (4 Models)
st.markdown('<div class="bright-card">', unsafe_allow_html=True)
st.markdown("### 📊 Model Comparison (4 Models)")
st.write(
    f"Comparing 4 models on the dataset — **{best_model_name}** currently has the highest test accuracy."
)
t_col, c_col = st.columns([1, 1.35])
with t_col:
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
with c_col:
    st.pyplot(draw_comparison_chart(comp_df), clear_figure=True)
st.markdown("</div>", unsafe_allow_html=True)
