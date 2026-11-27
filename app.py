
import streamlit as st
import pandas as pd
import io
import json
import hashlib
from pathlib import Path
from groq import Groq

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Universal AI Dataset Analyzer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #60a5fa;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background: #17243a;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263954;
}

div.stButton > button {
    background: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. GROQ API CONFIGURATION
# =====================================================

@st.cache_resource
def get_groq_client():

    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]

    else:
        key_path = Path(__file__).parent / "ss.streamlit"

        if not key_path.exists():
            raise FileNotFoundError(
                "Groq API key was not configured."
            )

        api_key = key_path.read_text(
            encoding="utf-8"
        ).strip()

    if not api_key:
        raise ValueError("Groq API key is empty.")

    return Groq(api_key=api_key)


# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.title("🤖 Universal AI Analyst")

st.sidebar.write(
    "Upload any CSV dataset and explore "
    "its information using Generative AI."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Your Dataset",
    type=["csv"]
)

st.sidebar.divider()

st.sidebar.caption(
    "Supported format: CSV"
)


# =====================================================
# 5. LOAD DATASET
# =====================================================

if uploaded_file is None:

    st.markdown(
        '<div class="main-title">'
        '🤖 Universal AI Dataset Analyzer'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload your dataset and interact with it '
        'using an intelligent AI data analyst.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info("Please upload a CSV dataset to get started.")

    st.stop()


try:

    file_bytes = uploaded_file.getvalue()

    # Try different encodings
    try:
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            encoding="utf-8"
        )

    except UnicodeDecodeError:
        df = pd.read_csv(
            io.BytesIO(file_bytes),
            encoding="latin1"
        )

    if df.empty:
        st.warning("The uploaded dataset is empty.")
        st.stop()

    if len(df.columns) == 0:
        st.warning("No columns were found in the dataset.")
        st.stop()

except Exception as e:

    st.error(f"Unable to load dataset: {e}")
    st.stop()


# Reset chat when a different dataset is uploaded

dataset_id = hashlib.md5(file_bytes).hexdigest()

if st.session_state.get("dataset_id") != dataset_id:

    st.session_state.dataset_id = dataset_id
    st.session_state.chat_history = []


# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    '🤖 Universal AI Dataset Analyzer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An intelligent platform to analyze any dataset, '
    'discover patterns, understand statistics, '
    'and receive insights using Generative AI.'
    '</div>',
    unsafe_allow_html=True
)

st.success(f"Successfully loaded: {uploaded_file.name}")


# =====================================================
# 7. DATASET OVERVIEW
# =====================================================

st.subheader("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric("Total Columns", f"{len(df.columns):,}")

with col3:
    st.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

with col4:
    st.metric(
        "Duplicate Records",
        f"{df.duplicated().sum():,}"
    )


# =====================================================
# 8. DATASET EXPLORATION
# =====================================================

st.divider()

st.subheader("🔍 Explore Your Dataset")

with st.expander("View Dataset", expanded=True):

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.caption(
        f"Showing first 20 records out of {len(df):,}."
    )

    st.write("### Column Information")

    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })

    st.dataframe(
        column_info,
        use_container_width=True
    )


# =====================================================
# 9. AUTOMATIC DATA ANALYSIS USING PANDAS
# =====================================================

def analyze_dataset(data):

    analysis = {}

    # Basic information
    analysis["dataset_shape"] = {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1])
    }

    # Column information
    analysis["columns"] = {}

    for column in data.columns:

        series = data[column]

        analysis["columns"][column] = {
            "data_type": str(series.dtype),
            "missing_values": int(series.isnull().sum()),
            "unique_values": int(series.nunique()),
        }

    # Numeric analysis
    numeric_data = data.select_dtypes(
        include="number"
    )

    analysis["numeric_summary"] = {}

    if not numeric_data.empty:

        summary = numeric_data.describe().round(2)

        analysis["numeric_summary"] = (
            summary.to_dict()
        )

    # Categorical analysis
    analysis["categorical_summary"] = {}

    categorical_data = data.select_dtypes(
        include=["object", "category", "bool"]
    )

    for column in categorical_data.columns:

        counts = (
            data[column]
            .value_counts(dropna=False)
            .head(10)
        )

        analysis["categorical_summary"][column] = {
            str(key): int(value)
            for key, value in counts.items()
        }

    # Duplicate records
    analysis["duplicate_records"] = int(
        data.duplicated().sum()
    )

    # Correlation analysis
    analysis["correlations"] = {}

    if len(numeric_data.columns) >= 2:

        correlation = numeric_data.corr().round(2)

        analysis["correlations"] = (
            correlation.to_dict()
        )

    # Date column detection
    analysis["date_summary"] = {}

    for column in data.columns:

        if (
            pd.api.types.is_datetime64_any_dtype(data[column])
            or any(word in column.lower()
                   for word in ["date", "time", "timestamp"])
        ):

            try:

                dates = pd.to_datetime(
                    data[column],
                    errors="coerce"
                ).dropna()

                if not dates.empty:

                    analysis["date_summary"][column] = {
                        "earliest": str(dates.min()),
                        "latest": str(dates.max())
                    }

            except Exception:
                pass

    return analysis


# Run analysis on the complete dataset

with st.spinner("Analyzing your complete dataset..."):

    dataset_analysis = analyze_dataset(df)

st.success("Automatic dataset analysis completed.")


# =====================================================
# 10. NUMERIC DATA VISUALIZATION
# =====================================================

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

if numeric_columns:

    st.divider()

    st.subheader("📈 Data Visualization")

    selected_column = st.selectbox(
        "Select a numeric column",
        numeric_columns
    )

    st.bar_chart(
        df[selected_column].dropna().head(100)
    )


# =====================================================
# 11. BUILD AI PROMPT
# =====================================================

def build_analysis_prompt(analysis, sample_data, question):

    analysis_json = json.dumps(
        analysis,
        indent=2,
        default=str
    )

    prompt = f"""
You are a professional AI data analyst.

A user has uploaded a dataset and wants information
about that dataset.

DATASET ANALYSIS:
{analysis_json}

SAMPLE DATA:
{sample_data}

USER QUESTION:
{question}

STRICT INSTRUCTIONS:

1. Answer the user's question directly.
2. Provide only relevant information and findings.
3. Use simple, clear and professional language.
4. Use bullet points when appropriate.
5. Use actual statistics from the dataset analysis.
6. Never invent values or unsupported findings.
7. Do not generate SQL queries.
8. Do not generate Python code.
9. Do not provide programming instructions.
10. Do not suggest additional queries or next steps.
11. Do not include unnecessary recommendations.
12. Do not add unrelated technical explanations.
13. If information is unavailable, clearly state:
    "The requested information is not available
    in the provided dataset."
14. The sample data contains only a portion of the
    dataset. Use the complete dataset statistics
    provided above whenever possible.
15. Do not assume that every dataset is about banking.
    Understand the actual uploaded dataset.

FINAL RESPONSE:

Give only useful information relevant to the question.
Avoid unnecessary introductions and conclusions.
"""

    return prompt


# =====================================================
# 12. AI RESPONSE FUNCTION
# =====================================================

def analyze_with_ai(question):

    client = get_groq_client()

    # Sample is supplementary; Pandas analysis above
    # is calculated using the complete dataset.
    sample_data = df.head(15).to_csv(index=False)

    prompt = build_analysis_prompt(
        dataset_analysis,
        sample_data,
        question
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# =====================================================
# 13. AI CHAT ASSISTANT
# =====================================================

st.divider()

st.subheader("💬 Ask Your Dataset")

st.write(
    "Ask questions about your uploaded dataset "
    "in normal English."
)

# Display chat history

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input

question = st.chat_input(
    "Ask anything about your dataset..."
)

if question:

    st.session_state.chat_history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Analyzing your dataset..."):

            try:

                answer = analyze_with_ai(question)

                st.markdown(answer)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(
                    f"Unable to generate response: {e}"
                )


# =====================================================
# 14. CLEAR CHAT
# =====================================================

if st.session_state.chat_history:

    if st.button("🗑️ Clear Chat"):

        st.session_state.chat_history = []
        st.rerun()


# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.caption(
    "Universal AI Dataset Analyzer | "
    "Powered by Python, Pandas, Streamlit and Groq"
)
