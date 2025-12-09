
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
try:
    import openai
except Exception:
    openai = None
import os
import html as _html

st.set_page_config(page_title="Mental Health & Social Media App", layout="wide")

# --- Optional hardcoded config (FOR LOCAL TESTING ONLY) ---
# If you want the app to always use a specific API key or model without
# setting environment variables, set them here. WARNING: do NOT commit
# real keys to version control. Prefer Streamlit secrets or OS env vars.
# Example:
# DEFAULT_GROQ_API_KEY = "gsk_..."
# DEFAULT_OPENAI_API_KEY = "sk_..."
# DEFAULT_PROVIDER = "groq"  # or "openai"
# DEFAULT_MODEL_GROQ = "llama-3.1-8b-instant"
# DEFAULT_MODEL_OPENAI = "gpt-3.5-turbo"

DEFAULT_GROQ_API_KEY = None
DEFAULT_OPENAI_API_KEY = None
DEFAULT_PROVIDER = None
DEFAULT_MODEL_GROQ = "llama-3.1-8b-instant"
DEFAULT_MODEL_OPENAI = "gpt-3.5-turbo"

# Theme color palette (purple → pink → blue → cyan)
THEME_COLORS = ["#667eea", "#764ba2", "#f093fb", "#4facfe", "#00f2fe"]
THEME_CONTINUOUS = ["#764ba2", "#f093fb", "#4facfe", "#00f2fe"]


def _inject_styles():
    st.markdown(
        """
        <style>
        /* Vibrant animated gradient background */
        .stApp { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 25%, #f093fb 50%, #4facfe 75%, #00f2fe 100%);
            background-size: 400% 400%;
            animation: gradient 15s ease infinite;
            min-height: 100vh;
            color: white !important;
        }
        
        /* Force all text to white */
        body, .stApp, .stApp * {
            color: white !important;
        }
        
        /* Markdown text */
        [data-testid="stMarkdownContainer"] {
            color: white !important;
        }
        
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] p {
            color: white !important;
        }
        
        /* Headers */
        .stTitle, .stSubtitle {
            color: white !important;
        }
        
        /* Text input labels */
        label {
            color: white !important;
        }
        
        /* DataFrame text */
        .stDataFrame {
            color: white !important;
        }
        
        /* Warning, error, success, info boxes text */
        .stAlert {
            color: white !important;
        }
        
        @keyframes gradient {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        /* Enhanced header styling */
        .mh-header { 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px 24px;
            border-radius: 15px;
            color: #fff;
            box-shadow: 0 8px 32px rgba(102, 126, 234, 0.35);
            border: 1px solid rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(10px);
        }
        
        .mh-title { 
            font-size: 28px; 
            font-weight: 800; 
            margin: 0;
            letter-spacing: -0.5px;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.1);
        }
        
        .mh-sub { 
            font-size: 14px; 
            opacity: 0.95; 
            margin-top: 8px;
            font-weight: 500;
        }

        /* Metrics cards with hover effect */
        [data-testid="metric-container"] {
            background: rgba(0, 0, 0, 0.3) !important;
            border-radius: 12px !important;
            padding: 16px !important;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2) !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
            transition: transform 0.3s ease, box-shadow 0.3s ease !important;
        }
        
        [data-testid="metric-container"]:hover {
            transform: translateY(-4px) !important;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3) !important;
        }

        /* Metric text colors */
        [data-testid="stMetricValue"] {
            color: white !important;
            font-weight: 700 !important;
        }
        
        [data-testid="stMetricLabel"] {
            color: white !important;
            font-weight: 600 !important;
        }

        /* Section divider */
        hr {
            border: 0;
            height: 2px;
            background: linear-gradient(90deg, rgba(102, 126, 234, 0.3), rgba(240, 147, 251, 0.3), rgba(102, 126, 234, 0.3));
            margin: 24px 0;
        }

        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea, #764ba2) !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 10px 20px !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
        }
        
        .stButton > button:hover {
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.5) !important;
            transform: translateY(-2px) !important;
        }

        /* Text area styling */
        .stTextArea > textarea {
            border-radius: 8px !important;
            border: 2px solid rgba(255, 255, 255, 0.3) !important;
            background-color: rgba(255, 255, 255, 0.9) !important;
            color: black !important;
        }
        
        .stTextArea > textarea:focus {
            border-color: #4facfe !important;
            box-shadow: 0 0 0 0.2rem rgba(79, 172, 254, 0.25) !important;
            color: black !important;
        }
        
        .stTextArea > textarea::placeholder {
            color: rgba(0, 0, 0, 0.5) !important;
        }
        
        .stTextArea > label {
            color: white !important;
        }

        /* Expander styling */
        [data-testid="stExpander"] {
            background: rgba(0, 0, 0, 0.25) !important;
            border-radius: 10px !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
        }
        
        [data-testid="stExpander"] > div {
            color: white !important;
        }

        /* Text input styling */
        .stTextInput > input {
            border-radius: 8px !important;
            border: 2px solid rgba(255, 255, 255, 0.3) !important;
            background-color: rgba(255, 255, 255, 0.9) !important;
            color: black !important;
        }
        
        .stTextInput > input:focus {
            border-color: #4facfe !important;
            box-shadow: 0 0 0 0.2rem rgba(79, 172, 254, 0.25) !important;
            color: black !important;
        }
        
        .stTextInput > input::placeholder {
            color: rgba(0, 0, 0, 0.5) !important;
        }
        
        .stTextInput > label {
            color: white !important;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: rgba(0, 0, 0, 0.4) !important;
            box-shadow: 0 0 30px rgba(0, 0, 0, 0.2);
            color: white !important;
        }
        
        /* Keep most sidebar text white, but allow inputs/textareas to control their own color */
        [data-testid="stSidebar"] *:not(input):not(textarea) {
            color: white !important;
        }

        /* Chat box styles inside sidebar (black background, white text) */
        .chat-box {
            background: #ffffff !important;
            color: #000000 !important;
            padding: 10px !important;
            border-radius: 10px !important;
            margin-bottom: 8px !important;
            box-shadow: 0 4px 10px rgba(0,0,0,0.4) !important;
            font-size: 14px !important;
        }
        .chat-user { background: #0b0b0b !important; }
        .chat-ai { background: #141414 !important; }

        /* Make sidebar inputs dark so the chatbox matches */
        /* Broadly target textarea/input variants used by Streamlit in the sidebar */
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] .stTextArea textarea,
        [data-testid="stSidebar"] .stTextArea > textarea,
        [data-testid="stSidebar"] .stTextArea div textarea,
        .stTextArea textarea,
        .stTextArea > textarea,
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] .stTextInput input {
            background-color: #0b0b0b !important;
            color: #ffffff !important;
            border-radius: 8px !important;
            border: 1px solid rgba(255,255,255,0.06) !important;
        }

        [data-testid="stSidebar"] textarea::placeholder,
        [data-testid="stSidebar"] .stTextArea textarea::placeholder,
        [data-testid="stSidebar"] .stTextInput input::placeholder,
        .stTextArea textarea::placeholder,
        .stTextInput input::placeholder {
            color: rgba(255, 255, 255, 0.5) !important;
        }

        /* DataFrame styling */
        .stDataFrame {
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.1);
        }
        
        </style>
        """,
        unsafe_allow_html=True,
    )


# inject styles at import time so pages render colorful
try:
    _inject_styles()
except Exception:
    # fail silently if running in environments that block HTML injection
    pass

@st.cache_data
def load_data(path='Mental_Health_and_Social_Media_Balance_Dataset.csv'):
    # Try to read with User_ID forced to string to avoid pyarrow/arrow conversion errors
    try:
        df = pd.read_csv(path, dtype={'User_ID': str}, low_memory=False)
    except Exception:
        # Fallback: read normally then coerce
        df = pd.read_csv(path)

    # Normalize dtypes to avoid PyArrow serialization issues
    try:
        df = df.convert_dtypes()
    except Exception:
        pass

    # Ensure User_ID is string (many datasets mix numeric and string IDs)
    if 'User_ID' in df.columns:
        try:
            df['User_ID'] = df['User_ID'].astype(str)
        except Exception:
            df['User_ID'] = df['User_ID'].apply(lambda x: str(x) if pd.notna(x) else x)

    return df

@st.cache_data
def prepare_encoders(df):
    # Fit encoders on available categories so inputs use same mapping
    gender_enc = LabelEncoder()
    platform_enc = LabelEncoder()
    # Fill NA with string to avoid errors
    df_calc = df.copy()
    df_calc['Gender'] = df_calc['Gender'].astype(str)
    df_calc['Social_Media_Platform'] = df_calc['Social_Media_Platform'].astype(str)
    gender_enc.fit(df_calc['Gender'])
    platform_enc.fit(df_calc['Social_Media_Platform'])
    return gender_enc, platform_enc

@st.cache_data
def train_linear_model(df):
    df_model = df.copy()
    # Encode categories
    df_model['Gender'] = df_model['Gender'].astype(str)
    df_model['Social_Media_Platform'] = df_model['Social_Media_Platform'].astype(str)
    gender_enc, platform_enc = prepare_encoders(df_model)
    df_model['Gender_enc'] = gender_enc.transform(df_model['Gender'])
    df_model['Platform_enc'] = platform_enc.transform(df_model['Social_Media_Platform'])

    # Drop original categorical for modeling
    X = df_model[[ 'Age', 'Gender_enc', 'Daily_Screen_Time(hrs)', 'Sleep_Quality(1-10)',
                   'Stress_Level(1-10)', 'Days_Without_Social_Media', 'Exercise_Frequency(week)', 'Platform_enc' ]]
    y = df_model['Happiness_Index(1-10)']

    # Fill / coerce numeric
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.fillna(X.median())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Save artifacts
    artifacts = {
        'model': model,
        'scaler': scaler,
        'gender_enc': gender_enc,
        'platform_enc': platform_enc,
        'X_columns': X.columns.tolist(),
        'mse': mse,
        'r2': r2,
        'coef': model.coef_,
        'intercept': model.intercept_
    }
    return artifacts

# Load data and model
df = load_data()
art = train_linear_model(df)

# --- Sidebar for navigation ---
st.sidebar.title("Navigation")
# use a session-backed radio so other UI (assistant) can switch pages programmatically
page = st.sidebar.radio("Go to", ["Home", "Raw Data", "Visualizations", "ML Prediction", "Model Info"], key='page')

# --- Sidebar AI Assistant (simple, local) ---
if 'chat_msgs' not in st.session_state:
    st.session_state.chat_msgs = []

def _format_df_to_text(df_obj, max_rows=10):
    try:
        return df_obj.head(max_rows).to_string()
    except Exception:
        return str(df_obj.head(max_rows))

def process_chat(msg: str):
    """Simple command parser for dataset queries and small actions.
    Recognizes: columns, summary/describe, top platforms, average happiness,
    filter age > N / < N, show platform plot, go to <page>.
    """
    txt = msg.strip().lower()
    response = "Sorry — I didn't understand that. Try: 'columns', 'summary', 'top platforms', 'avg happiness', 'filter age > 30', 'show platforms', or 'go to Raw Data'."

    try:
        if 'columns' in txt:
            response = 'Columns: ' + ', '.join(df.columns.tolist())
        elif 'summary' in txt or 'describe' in txt:
            response = _format_df_to_text(df.describe(include='all'))
        elif 'top platform' in txt or 'top platforms' in txt or 'most used' in txt:
            pc = df['Social_Media_Platform'].value_counts()
            response = 'Top platforms:\n' + pc.head(10).to_string()
            # also show a small chart in sidebar
            st.sidebar.bar_chart(pc)
        elif 'avg happiness' in txt or 'average happiness' in txt:
            val = df['Happiness_Index(1-10)'].dropna().mean()
            response = f'Average Happiness Index: {val:.2f}' if not np.isnan(val) else 'No data available.'
        elif txt.startswith('filter age') or 'filter age' in txt:
            import re
            m = re.search(r'filter age\s*([<>]=?)?\s*(\d+)', txt)
            if m:
                op = m.group(1) or '>'
                n = int(m.group(2))
                if op.startswith('>'):
                    df_f = df[df['Age'].astype(float) > n]
                elif op.startswith('<'):
                    df_f = df[df['Age'].astype(float) < n]
                else:
                    df_f = df[df['Age'].astype(float) == n]
                st.session_state['df_filtered_preview'] = df_f
                st.session_state['page'] = 'Raw Data'
                response = f'Filtered rows where Age {op} {n}. Switched to Raw Data view.'
            else:
                response = "To filter, use 'filter age > 30' or 'filter age < 25'."
        elif 'show platforms' in txt or 'platform plot' in txt:
            pc = df['Social_Media_Platform'].value_counts()
            response = 'Showing platform usage chart below.'
            st.sidebar.bar_chart(pc)
        elif txt.startswith('go to '):
            # attempt to switch page
            target = msg.strip()[5:]
            pages = ["Home", "Raw Data", "Visualizations", "ML Prediction", "Model Info"]
            if target in pages:
                st.session_state['page'] = target
                response = f'Switched to {target}.'
            else:
                # case-insensitive match
                matches = [p for p in pages if p.lower() == target.lower()]
                if matches:
                    st.session_state['page'] = matches[0]
                    response = f'Switched to {matches[0]}.'
                else:
                    response = f'Unknown page: {target}. Available: {", ".join(pages)}'
        else:
            # Fallback: echo or small help
            response = "I can answer dataset questions: try 'columns', 'summary', 'top platforms', 'filter age > 30', or 'go to Raw Data'."
    except Exception as e:
        response = f'Error processing command: {e}'

    return response

# Auto-load API key from environment or Streamlit secrets
def _get_api_config():
    """Retrieve API key, provider and model.

    Order of precedence (highest -> lowest):
      1. Hardcoded DEFAULT_* values in this file (for local testing)
      2. `st.secrets` entries: GROQ_API_KEY or OPENAI_API_KEY
      3. OS environment variables: GROQ_API_KEY or OPENAI_API_KEY

    Returns: (api_key, provider, model_name)
    provider is one of: 'groq' or 'openai' (or None)
    """
    # 1) Check hardcoded defaults
    if DEFAULT_PROVIDER:
        provider = DEFAULT_PROVIDER.lower()
        if provider == 'groq' and DEFAULT_GROQ_API_KEY:
            return DEFAULT_GROQ_API_KEY, 'groq', (DEFAULT_MODEL_GROQ or DEFAULT_MODEL_OPENAI)
        if provider == 'openai' and DEFAULT_OPENAI_API_KEY:
            return DEFAULT_OPENAI_API_KEY, 'openai', (DEFAULT_MODEL_OPENAI or DEFAULT_MODEL_GROQ)

    # 2) Check Streamlit secrets
    try:
        if hasattr(st, 'secrets'):
            if "GROQ_API_KEY" in st.secrets:
                return st.secrets["GROQ_API_KEY"], 'groq', DEFAULT_MODEL_GROQ
            if "OPENAI_API_KEY" in st.secrets:
                return st.secrets["OPENAI_API_KEY"], 'openai', DEFAULT_MODEL_OPENAI
    except Exception:
        pass

    # 3) Check environment variables
    if os.environ.get("GROQ_API_KEY"):
        return os.environ.get("GROQ_API_KEY"), 'groq', DEFAULT_MODEL_GROQ
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ.get("OPENAI_API_KEY"), 'openai', DEFAULT_MODEL_OPENAI

    # 4) Fallback to any hardcoded key if present
    if DEFAULT_GROQ_API_KEY:
        return DEFAULT_GROQ_API_KEY, 'groq', DEFAULT_MODEL_GROQ
    if DEFAULT_OPENAI_API_KEY:
        return DEFAULT_OPENAI_API_KEY, 'openai', DEFAULT_MODEL_OPENAI

    return None, None, None

# (API setup instructions removed per request)

# Sidebar AI Assistant (general-purpose chatbox)
st.sidebar.title("🤖 AI Mentor")
st.sidebar.markdown("Use the chatbox below for general questions or dataset queries.")

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []  # list of {'role': 'user'|'assistant', 'content': str}

# Render chat history as styled HTML boxes
with st.sidebar.container():
    for msg in st.session_state.chat_history:
        content = _html.escape(str(msg.get('content', ''))).replace('\n', '<br/>')
        if msg.get('role') == 'user':
            st.sidebar.markdown(f'<div class="chat-box chat-user"><strong>You:</strong><div style="margin-top:6px">{content}</div></div>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown(f'<div class="chat-box chat-ai"><strong>AI:</strong><div style="margin-top:6px">{content}</div></div>', unsafe_allow_html=True)

user_question = st.sidebar.text_area(
    "Your question:",
    placeholder="Ask anything — dataset questions or general chat...",
    key='user_question_input',
    height=100
)

cols = st.sidebar.columns([1,1])
send_btn = cols[0].button("Send", use_container_width=True)
clear_btn = cols[1].button("Clear Chat", use_container_width=True)

if clear_btn:
    st.session_state.chat_history = []

if send_btn:
    if not user_question.strip():
        st.sidebar.warning("Please enter a question to send.")
    else:
        # Append user message to history
        st.session_state.chat_history.append({'role': 'user', 'content': user_question})

        try:
            api_key, provider, model_name = _get_api_config()

            if not api_key:
                st.sidebar.error("❌ API Key not found! Set GROQ_API_KEY or OPENAI_API_KEY in environment variables or Streamlit secrets.")
                # Also provide local fallback processing
                ans = process_chat(user_question)
                st.session_state.chat_history.append({'role': 'assistant', 'content': ans})
            else:
                try:
                    # Import LangChain chat message types
                    try:
                        from langchain.chat_models import ChatOpenAI
                        from langchain.schema import HumanMessage, AIMessage, SystemMessage
                    except Exception:
                        from langchain_openai import ChatOpenAI
                        from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

                    # Build messages list (history)
                    messages = []

                    for m in st.session_state.chat_history:
                        if m['role'] == 'user':
                            messages.append(HumanMessage(content=m['content']))
                        else:
                            messages.append(AIMessage(content=m['content']))

                    # Configure LLM based on provider
                    if provider == 'groq':
                        chosen_model = model_name or DEFAULT_MODEL_GROQ
                        llm = ChatOpenAI(
                            model_name=chosen_model,
                            temperature=0.5,
                            openai_api_key=api_key,
                            openai_api_base="https://api.groq.com/openai/v1"
                        )
                        provider_label = "🚀 Groq"
                    else:
                        chosen_model = model_name or DEFAULT_MODEL_OPENAI
                        llm = ChatOpenAI(
                            model_name=chosen_model,
                            temperature=0.5,
                            openai_api_key=api_key
                        )
                        provider_label = "🤖 OpenAI"

                    # Call the LLM using invoke()
                    response = llm.invoke(messages)

                    # Extract text from response
                    if hasattr(response, 'content') and isinstance(getattr(response, 'content'), str):
                        assistant_text = response.content
                    else:
                        # Some LangChain versions return a list-like or object
                        try:
                            assistant_text = str(response)
                        except Exception:
                            assistant_text = "(no response)"

                    st.session_state.chat_history.append({'role': 'assistant', 'content': assistant_text})

                except Exception as e:
                    st.sidebar.error(f"⚠️ LLM Error: {str(e)[:200]}")
                    ans = process_chat(user_question)
                    st.session_state.chat_history.append({'role': 'assistant', 'content': ans})

        except Exception as e:
            st.sidebar.error(f"⚠️ Unable to fetch AI response: {str(e)[:200]}")

# --- Home ---
if page == "Home":
        # Colored header and richer summary area
        st.markdown(
                """
                <div class="mh-header">
                    <div style="display:flex;align-items:center;justify-content:space-between;">
                        <div>
                            <div class="mh-title">Mental Health & Social Media Balance - Interactive App</div>
                            <div class="mh-sub">Explore patterns, visualize distributions, and try a simple ML prediction.</div>
                        </div>
                        <div style="text-align:right;font-size:12px;color:#eef2ff"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
        )

        st.markdown("\n")
        # Key top-line metrics + small visualizations
        try:
            avg_hap = df['Happiness_Index(1-10)'].dropna().mean()
            avg_screen = df['Daily_Screen_Time(hrs)'].dropna().mean()
            avg_sleep = df['Sleep_Quality(1-10)'].dropna().mean()
            avg_stress = df['Stress_Level(1-10)'].dropna().mean()
            total_rows = len(df)
            unique_platforms = df['Social_Media_Platform'].nunique()
        except Exception:
            avg_hap = avg_screen = avg_sleep = avg_stress = total_rows = unique_platforms = None

        c1, c2, c3, c4 = st.columns([1.2,1,1,1])
        c1.metric("Avg Happiness", f"{avg_hap:.2f}" if avg_hap is not None else "n/a")
        c2.metric("Avg Screen Time (hrs)", f"{avg_screen:.1f}" if avg_screen is not None else "n/a")
        c3.metric("Avg Sleep Quality", f"{avg_sleep:.1f}" if avg_sleep is not None else "n/a")
        c4.metric("Avg Stress Level", f"{avg_stress:.1f}" if avg_stress is not None else "n/a")

        st.markdown("---")

        # Add a row with three summary cards and a small pie chart
        a1, a2 = st.columns([2,1])
        with a1:
            st.subheader("Quick Insights")
            st.markdown("- **Rows:** %s<br>- **Platforms:** %s<br>- **Columns:** %s" % (
                (total_rows if total_rows is not None else "n/a"),
                (unique_platforms if unique_platforms is not None else "n/a"),
                len(df.columns)
            ), unsafe_allow_html=True)
            st.markdown("\n**Missing values (top 5 columns):**")
            mv = df.isna().sum().sort_values(ascending=False).head(5)
            st.table(mv.rename('missing_count'))

        with a2:
            st.subheader("Platform Share")
            try:
                pcounts = df['Social_Media_Platform'].value_counts()
                figp = px.pie(names=pcounts.index, values=pcounts.values, color_discrete_sequence=THEME_COLORS)
                figp.update_layout(margin=dict(t=0,b=0,l=0,r=0), template='plotly_white')
                st.plotly_chart(figp, use_container_width=True)
            except Exception:
                st.write(pcounts)

        st.markdown("---")

        # Show sample rows and distribution histogram
        s1, s2 = st.columns([1,1])
        with s1:
            st.subheader("Sample of the data")
            st.dataframe(df.head(8))
        with s2:
            st.subheader("Happiness distribution")
            try:
                figh = px.histogram(df, x='Happiness_Index(1-10)', nbins=10, color_discrete_sequence=[THEME_COLORS[2]])
                figh.update_layout(template='plotly_white', xaxis_title='Happiness (1-10)')
                st.plotly_chart(figh, use_container_width=True)
            except Exception:
                st.write(df['Happiness_Index(1-10)'].value_counts().sort_index())

        st.markdown("---")
        st.subheader("Dataset summary")
        st.write(df.describe(include='all'))

# --- Raw Data ---
elif page == "Raw Data":
    st.title("Raw Dataset")
    st.write("Preview of the data loaded from: /mnt/data/Mental_Health_and_Social_Media_Balance_Dataset.csv")
    st.dataframe(df)

    st.markdown("**Download sample (in-memory)**")
    st.download_button("Download CSV", df.to_csv(index=False).encode('utf-8'), "data_sample.csv", "text/csv")

# --- Visualizations ---
elif page == "Visualizations":
    st.title("Interactive Visualizations")

    col1, col2 = st.columns([2,1])
    with col1:
        st.subheader("Screen Time vs Happiness")
        try:
            fig = px.scatter(
                df,
                x='Daily_Screen_Time(hrs)',
                y='Happiness_Index(1-10)',
                color='Social_Media_Platform',
                size='Stress_Level(1-10)',
                hover_data=['Age','Gender'],
                color_discrete_sequence=THEME_COLORS,
            )
            fig.update_layout(template='plotly_white')
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.write("Plotly not available — falling back to simple chart")
            st.scatter_chart(df[['Daily_Screen_Time(hrs)','Happiness_Index(1-10)']])

        st.subheader("Correlation Heatmap")
        # heatmap using plotly
        corr = df.select_dtypes(include=[np.number]).corr()
        try:
            fig2 = px.imshow(corr, text_auto=True, color_continuous_scale=THEME_CONTINUOUS)
            fig2.update_layout(template='plotly_white')
            st.plotly_chart(fig2, use_container_width=True)
        except Exception:
            st.write(corr)

    with col2:
        st.subheader("Platform Usage")
        platform_count = df['Social_Media_Platform'].value_counts()
        st.bar_chart(platform_count)

        st.subheader("Age Distribution")
        try:
            fig_age = px.histogram(df, x='Age', nbins=20, color_discrete_sequence=[THEME_COLORS[0]])
            fig_age.update_layout(template='plotly_white', xaxis_title='Age', yaxis_title='Count')
            st.plotly_chart(fig_age, use_container_width=True)
        except Exception:
            # fallback: convert to counts and show bar chart
            counts = df['Age'].dropna()
            try:
                counts = counts.astype(int).value_counts().sort_index()
            except Exception:
                counts = counts.astype(str).value_counts().sort_index()
            st.bar_chart(counts)

    st.markdown("---")
    st.subheader("Advanced: Select two variables to plot")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    x_sel = st.selectbox('X axis', numeric_cols, index=numeric_cols.index('Daily_Screen_Time(hrs)') if 'Daily_Screen_Time(hrs)' in numeric_cols else 0)
    y_sel = st.selectbox('Y axis', numeric_cols, index=numeric_cols.index('Happiness_Index(1-10)') if 'Happiness_Index(1-10)' in numeric_cols else 1)
    fig3 = px.scatter(df, x=x_sel, y=y_sel, color='Social_Media_Platform', hover_data=['Age','Gender'], color_discrete_sequence=THEME_COLORS)
    st.plotly_chart(fig3, use_container_width=True)

    # Offer legacy/simple charts so original visual content remains available
    show_simple = st.checkbox("Show simple/static charts (legacy)")
    if show_simple:
        import matplotlib.pyplot as _plt
        import seaborn as _sns

        st.markdown("**Legacy: Screen Time vs Happiness (simple)**")
        try:
            # simple scatter using Streamlit's built-in simple chart (keeps minimal footprint)
            st.write(df[[ 'Daily_Screen_Time(hrs)', 'Happiness_Index(1-10)' ]].dropna())
            chart_fig = _plt.figure(figsize=(6,4))
            _sns.scatterplot(data=df, x='Daily_Screen_Time(hrs)', y='Happiness_Index(1-10)', hue='Social_Media_Platform', palette='dark')
            _plt.xlabel('Daily Screen Time (hrs)')
            _plt.ylabel('Happiness Index (1-10)')
            st.pyplot(chart_fig)
        except Exception:
            st.write("Could not render legacy scatter — showing table instead.")

        st.markdown("**Legacy: Age Distribution (simple histogram)**")
        try:
            hist_fig = _plt.figure(figsize=(6,4))
            _plt.hist(df['Age'].dropna().astype(float), bins=20, color='#636EFA', edgecolor='white')
            _plt.xlabel('Age')
            _plt.ylabel('Count')
            st.pyplot(hist_fig)
        except Exception:
            st.write("Could not render legacy histogram — showing counts instead.")
            counts = df['Age'].dropna()
            try:
                counts = counts.astype(int).value_counts().sort_index()
            except Exception:
                counts = counts.astype(str).value_counts().sort_index()
            st.bar_chart(counts)

# --- ML Prediction ---
elif page == "ML Prediction":
    st.title("Predict Happiness Index")
    st.write("Enter feature values on the left and get a prediction from the linear regression model.")

    # Input controls (immediate widgets with a Predict button)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input('Age', min_value=10, max_value=100, value=25, key='age_input')
        gender = st.selectbox('Gender', options=df['Gender'].astype(str).unique().tolist(), key='gender_input')
        screen_time = st.number_input('Daily Screen Time (hrs)', min_value=0.0, max_value=24.0, value=5.0, step=0.1, format="%.1f", key='screen_time_input')
        sleep_q = st.slider('Sleep Quality (1-10)', 1.0, 10.0, 6.0, key='sleep_q_input')
    with c2:
        stress = st.slider('Stress Level (1-10)', 1.0, 10.0, 6.0, key='stress_input')
        days_without = st.number_input('Days Without Social Media', min_value=0, max_value=30, value=2, key='days_input')
        exercise = st.number_input('Exercise Frequency (per week)', min_value=0, max_value=14, value=3, key='exercise_input')
        platform = st.selectbox('Social Media Platform', options=df['Social_Media_Platform'].astype(str).unique().tolist(), key='platform_input')

    submitted = st.button('Predict')

    if submitted:
        # encode inputs
        gender_enc = art['gender_enc']
        platform_enc = art['platform_enc']
        try:
            gender_val = gender_enc.transform([str(gender)])[0]
        except Exception:
            # unseen category -> add as new category index (last+1)
            gender_val = 0
        try:
            platform_val = platform_enc.transform([str(platform)])[0]
        except Exception:
            platform_val = 0

        input_df = pd.DataFrame([{
            'Age': age,
            'Gender_enc': gender_val,
            'Daily_Screen_Time(hrs)': screen_time,
            'Sleep_Quality(1-10)': sleep_q,
            'Stress_Level(1-10)': stress,
            'Days_Without_Social_Media': days_without,
            'Exercise_Frequency(week)': exercise,
            'Platform_enc': platform_val
        }])

        X_input = art['scaler'].transform(input_df[art['X_columns']])
        pred = art['model'].predict(X_input)[0]
        st.success(f"Predicted Happiness Index: {pred:.2f}  (scale 1-10)")

# --- Model Info ---
elif page == "Model Info":
    st.title("Model Information & Diagnostics")
    st.write("Linear Regression trained on features: ")
    st.write(art['X_columns'])
    st.write(f"Intercept: {art['intercept']:.4f}")
    coefs = pd.Series(art['coef'], index=art['X_columns']).sort_values(ascending=False)
    st.subheader("Coefficients")
    st.dataframe(coefs)
    st.write(f"Mean Squared Error (test): {art['mse']:.4f}")
    st.write(f"R2 Score (test): {art['r2']:.4f}")
    st.markdown("---")
    st.subheader("Residuals")
    # compute residuals for test set
    # Recompute test split to show residuals
    df_model = df.copy()
    df_model['Gender'] = df_model['Gender'].astype(str)
    df_model['Social_Media_Platform'] = df_model['Social_Media_Platform'].astype(str)
    df_model['Gender_enc'] = art['gender_enc'].transform(df_model['Gender'])
    df_model['Platform_enc'] = art['platform_enc'].transform(df_model['Social_Media_Platform'])
    X_full = df_model[art['X_columns']]
    y_full = df_model['Happiness_Index(1-10)']
    X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_full, y_full, test_size=0.2, random_state=42)
    X_test_fs = art['scaler'].transform(X_test_f)
    y_pred_f = art['model'].predict(X_test_fs)
    resid = y_test_f - y_pred_f
    resid_df = pd.DataFrame({'Actual': y_test_f, 'Predicted': y_pred_f, 'Residual': resid})
    st.dataframe(resid_df.reset_index(drop=True))

    fig_resid = px.histogram(resid_df, x='Residual', nbins=20, color_discrete_sequence=[THEME_COLORS[1]])
    st.plotly_chart(fig_resid, use_container_width=True)

