import streamlit as st
import pandas as pd
from pypdf import PdfReader
from supabase import create_client
from io import BytesIO
from collections import Counter
import re
import math
import html


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ForensicQuery",
    page_icon="🔎",
    layout="wide"
)

MIN_RELEVANCE_SCORE = 0.08

STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and",
    "or", "of", "to", "in", "on", "for", "with", "by",
    "from", "at", "as", "this", "that", "these", "those",
    "find", "show", "me", "all", "involving", "related",
    "about", "between", "into", "which", "who", "what",
    "where", "when", "has", "have", "had", "been"
}


# =========================================================
# SESSION STATE INITIALIZATION
# =========================================================

if "user" not in st.session_state:
    st.session_state.user = None

if "supabase_client" not in st.session_state:
    st.session_state.supabase_client = None

if "last_search" not in st.session_state:
    st.session_state.last_search = None


# =========================================================
# SUPABASE CONNECTION
# =========================================================

def get_supabase_client():

    try:
        if st.session_state.supabase_client is None:

            if "supabase" not in st.secrets:
                raise ValueError(
                    "The [supabase] section is missing from "
                    ".streamlit/secrets.toml"
                )

            url = st.secrets["supabase"].get("url")
            key = st.secrets["supabase"].get("key")

            if not url:
                raise ValueError("Supabase URL is missing.")

            if not key:
                raise ValueError("Supabase publishable key is missing.")

            if not url.startswith("https://"):
                raise ValueError("Supabase URL must start with https://")

            st.session_state.supabase_client = create_client(
                url,
                key
            )

        return st.session_state.supabase_client

    except Exception as e:

        st.error("Supabase connection failed.")
        st.exception(e)

        st.info(
            "Check your .streamlit/secrets.toml file, "
            "Supabase URL, publishable key and internet connection."
        )

        st.stop()


# =========================================================
# AUTHENTICATION FUNCTIONS
# =========================================================

def login_user(email, password):

    try:
        supabase = get_supabase_client()

        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })

        if response.user:

            st.session_state.user = {
                "id": str(response.user.id),
                "email": response.user.email
            }

            st.session_state.last_search = None

            st.success("Login successful!")
            st.rerun()

    except Exception as e:
        st.error(f"Login failed: {str(e)}")


def register_user(email, password):

    try:
        supabase = get_supabase_client()

        response = supabase.auth.sign_up({
            "email": email,
            "password": password
        })

        if response.user:

            if response.session:

                st.session_state.user = {
                    "id": str(response.user.id),
                    "email": response.user.email
                }

                st.success("Account created successfully!")
                st.rerun()

            else:

                st.success(
                    "Account created! Please check your email "
                    "and confirm your account before logging in."
                )

        else:
            st.error("Account creation failed.")

    except Exception as e:
        st.error(f"Registration failed: {str(e)}")


def logout_user():

    try:
        supabase = get_supabase_client()
        supabase.auth.sign_out()

    except Exception:
        pass

    st.session_state.user = None
    st.session_state.supabase_client = None
    st.session_state.last_search = None

    st.rerun()


# =========================================================
# TOKENIZATION
# =========================================================

def tokenize(text):

    words = re.findall(r"\b[a-zA-Z0-9_.@:-]+\b", str(text).lower())

    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


# =========================================================
# IDENTIFIER EXTRACTION
# =========================================================

def extract_identifiers(text):

    identifiers = set()

    patterns = [
        r"\b[A-Z]{1,5}\d{2,10}\b",
        r"\b\d{1,4}[.-]\d{1,4}[.-]\d{1,4}[.-]\d{1,4}\b",
        r"\b[A-Z]{2,5}-\d{2,10}\b"
    ]

    for pattern in patterns:

        matches = re.findall(
            pattern,
            str(text),
            re.IGNORECASE
        )

        for match in matches:
            identifiers.add(match.lower())

    return identifiers


# =========================================================
# DOCUMENT SECTION EXTRACTION
# =========================================================

def split_into_sections(text, filename):

    sections = []

    paragraphs = re.split(r"\n\s*\n", text)

    for index, paragraph in enumerate(paragraphs):

        paragraph = paragraph.strip()

        if len(paragraph) > 10:

            sections.append({
                "content": paragraph,
                "file": filename,
                "location": f"Section {index + 1}"
            })

    if not sections and text.strip():

        sections.append({
            "content": text.strip(),
            "file": filename,
            "location": "Full document"
        })

    return sections


# =========================================================
# DOCUMENT PROCESSING
# =========================================================

def process_uploaded_file(uploaded_file):

    filename = uploaded_file.name
    extension = filename.lower().split(".")[-1]

    sections = []

    try:

        if extension == "pdf":

            pdf = PdfReader(uploaded_file)

            if pdf.is_encrypted:

                try:
                    pdf.decrypt("")
                except Exception:
                    st.warning(f"Could not decrypt {filename}.")
                    return []

            for page_number, page in enumerate(pdf.pages):

                text = page.extract_text() or ""

                page_sections = split_into_sections(
                    text,
                    filename
                )

                for section in page_sections:

                    section["location"] = (
                        f"Page {page_number + 1}, "
                        f"{section['location']}"
                    )

                    sections.append(section)

        elif extension == "txt":

            raw_text = uploaded_file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

            sections = split_into_sections(
                raw_text,
                filename
            )

        elif extension == "csv":

            df = pd.read_csv(uploaded_file)

            for index, row in df.iterrows():

                row_text = " | ".join(
                    f"{column}: {value}"
                    for column, value in row.items()
                    if pd.notna(value)
                )

                if row_text.strip():

                    sections.append({
                        "content": row_text,
                        "file": filename,
                        "location": f"Row {index + 1}"
                    })

        else:

            st.warning(
                f"Unsupported file format: {filename}"
            )

    except Exception as e:

        st.error(
            f"Error processing {filename}: {str(e)}"
        )

    return sections


# =========================================================
# TF-IDF CALCULATION
# =========================================================

def calculate_tfidf_scores(query, documents):

    query_tokens = tokenize(query)

    if not query_tokens or not documents:
        return []

    document_tokens = [
        tokenize(document["content"])
        for document in documents
    ]

    total_documents = len(documents)

    document_frequency = Counter()

    for tokens in document_tokens:

        for word in set(tokens):
            document_frequency[word] += 1

    def calculate_vector(tokens):

        frequency = Counter(tokens)
        vector = {}

        for word, count in frequency.items():

            tf = count / max(len(tokens), 1)

            idf = math.log(
                (total_documents + 1) /
                (document_frequency[word] + 1)
            ) + 1

            vector[word] = tf * idf

        return vector

    query_vector = calculate_vector(query_tokens)

    results = []

    for index, document in enumerate(documents):

        doc_vector = calculate_vector(
            document_tokens[index]
        )

        dot_product = sum(
            query_vector.get(word, 0) *
            doc_vector.get(word, 0)
            for word in query_vector
        )

        query_magnitude = math.sqrt(
            sum(value ** 2 for value in query_vector.values())
        )

        doc_magnitude = math.sqrt(
            sum(value ** 2 for value in doc_vector.values())
        )

        if query_magnitude == 0 or doc_magnitude == 0:
            similarity = 0

        else:

            similarity = (
                dot_product /
                (query_magnitude * doc_magnitude)
            )

        query_identifiers = extract_identifiers(query)

        document_identifiers = extract_identifiers(
            document["content"]
        )

        exact_matches = (
            query_identifiers.intersection(
                document_identifiers
            )
        )

        if exact_matches:
            similarity = min(1.0, similarity + 0.65)

        if similarity >= MIN_RELEVANCE_SCORE:

            results.append({
                "content": document["content"],
                "file": document["file"],
                "location": document["location"],
                "score": similarity,
                "identifiers": list(exact_matches),
                "keywords": list(
                    set(query_tokens).intersection(
                        set(document_tokens[index])
                    )
                )
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results


# =========================================================
# MATCH CLASSIFICATION
# =========================================================

def classify_match(result):

    if result["identifiers"]:

        return "Exact Identifier Match"

    elif result["keywords"]:

        return "Keyword Match"

    return "Relevance Match"


# =========================================================
# HIGHLIGHT MATCHING TEXT
# =========================================================

def highlight_text(content, keywords, identifiers):

    escaped_content = html.escape(str(content))

    terms = set(keywords) | set(identifiers)

    for term in sorted(
        terms,
        key=len,
        reverse=True
    ):

        if not term:
            continue

        pattern = re.compile(
            re.escape(html.escape(term)),
            re.IGNORECASE
        )

        escaped_content = pattern.sub(
            lambda match: (
                f"<mark>{match.group(0)}</mark>"
            ),
            escaped_content
        )

    return escaped_content


# =========================================================
# TRANSACTION EXTRACTION
# =========================================================

def extract_transactions(results):

    transactions = []

    pattern = re.compile(
        r"(?:from\s+account\s+)?"
        r"([A-Z]{1,5}\d{2,10})"
        r".{0,100}?"
        r"(?:to|transferred to|sent to)\s+"
        r"(?:account\s+)?"
        r"([A-Z]{1,5}\d{2,10})"
        r".{0,100}?"
        r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d{1,2})?)",
        re.IGNORECASE
    )

    for result in results:

        matches = pattern.findall(
            result["content"]
        )

        for source, destination, amount in matches:

            try:
                amount_value = float(
                    amount.replace(",", "")
                )

                transactions.append({
                    "From Account": source.upper(),
                    "To Account": destination.upper(),
                    "Amount (₹)": amount_value,
                    "Source File": result["file"]
                })

            except ValueError:
                continue

    unique_transactions = []
    seen = set()

    for transaction in transactions:

        key = (
            transaction["From Account"],
            transaction["To Account"],
            transaction["Amount (₹)"],
            transaction["Source File"]
        )

        if key not in seen:

            seen.add(key)
            unique_transactions.append(transaction)

    return unique_transactions


# =========================================================
# INVESTIGATION SUMMARY
# =========================================================

def show_investigation_summary(results):

    st.subheader("📊 Investigation Summary")

    if not results:

        st.info("No relevant evidence found.")
        return

    transactions = extract_transactions(results)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Evidence Sections",
        len(results)
    )

    col2.metric(
        "Transactions Found",
        len(transactions)
    )

    involved_accounts = set()

    for result in results:

        involved_accounts.update(
            extract_identifiers(result["content"])
        )

    col3.metric(
        "Identifiers Found",
        len(involved_accounts)
    )

    if transactions:

        st.markdown("#### 💳 Extracted Transactions")

        df = pd.DataFrame(transactions)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        total_amount = sum(
            transaction["Amount (₹)"]
            for transaction in transactions
        )

        st.metric(
            "Total Transaction Amount",
            f"₹{total_amount:,.2f}"
        )

    else:

        st.info(
            "No explicitly worded account-to-account "
            "transactions were extracted."
        )

    if involved_accounts:

        st.markdown("#### 🏦 Identifiers / Accounts")

        st.write(
            ", ".join(sorted(involved_accounts))
        )


# =========================================================
# SAVE INVESTIGATION HISTORY
# =========================================================

def save_investigation(name, question, results):

    try:

        supabase = get_supabase_client()

        user_id = st.session_state.user["id"]

        result_data = []

        for result in results:

            result_data.append({
                "content": result["content"],
                "file": result["file"],
                "location": result["location"],
                "score": result["score"],
                "identifiers": result["identifiers"],
                "keywords": result["keywords"],
                "match_type": classify_match(result)
            })

        data = {
            "user_id": user_id,
            "investigation_name": name,
            "question": question,
            "result_data": result_data
        }

        supabase.table(
            "investigation_history"
        ).insert(data).execute()

        st.success("Investigation saved successfully!")

    except Exception as e:

        st.error(
            f"Could not save investigation: {str(e)}"
        )


# =========================================================
# INVESTIGATION HISTORY
# =========================================================

def show_history():

    st.title("📁 Investigation History")

    try:

        supabase = get_supabase_client()

        user_id = st.session_state.user["id"]

        response = (
            supabase.table("investigation_history")
            .select("*")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )

        records = response.data or []

        if not records:

            st.info(
                "You have not saved any investigations yet."
            )

            return

        for record in records:

            with st.expander(
                f"🔎 {record['investigation_name']} "
                f"— {record['created_at'][:10]}"
            ):

                st.write(
                    f"**Investigation Question:** "
                    f"{record['question']}"
                )

                results = record.get("result_data", [])

                st.write(
                    f"**Evidence Sections:** {len(results)}"
                )

                for index, result in enumerate(results):

                    st.markdown(
                        f"**Result {index + 1}**"
                    )

                    st.caption(
                        f"File: {result['file']} | "
                        f"Location: {result['location']} | "
                        f"Match: {result['match_type']}"
                    )

                    st.write(result["content"])

                if st.button(
                    "🗑️ Delete Investigation",
                    key=f"delete_{record['id']}"
                ):

                    try:

                        supabase.table(
                            "investigation_history"
                        ).delete().eq(
                            "id", record["id"]
                        ).eq(
                            "user_id", user_id
                        ).execute()

                        st.success(
                            "Investigation deleted."
                        )

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Deletion failed: {str(e)}"
                        )

    except Exception as e:

        st.error(
            f"Could not load investigation history: {str(e)}"
        )


# =========================================================
# LOGIN / REGISTRATION SCREEN
# =========================================================

def show_authentication():

    st.title("🔎 ForensicQuery")

    st.subheader(
        "TF-IDF-Based Intelligent Evidence Retrieval System"
    )

    st.write(
        "Securely search, retrieve and analyze "
        "digital evidence."
    )

    st.divider()

    login_tab, register_tab = st.tabs([
        "🔐 Login",
        "📝 Create Account"
    ])

    with login_tab:

        st.markdown("### Welcome Back")

        with st.form("login_form"):

            email = st.text_input(
                "Email Address",
                key="login_email"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            submitted = st.form_submit_button(
                "Login",
                use_container_width=True
            )

            if submitted:

                if not email or not password:

                    st.warning(
                        "Please enter your email and password."
                    )

                else:

                    login_user(
                        email.strip(),
                        password
                    )

    with register_tab:

        st.markdown("### Create Your Account")

        with st.form("register_form"):

            email = st.text_input(
                "Email Address",
                key="register_email"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="register_password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Create Account",
                use_container_width=True
            )

            if submitted:

                if not email or not password:

                    st.warning(
                        "Please fill in all required fields."
                    )

                elif password != confirm_password:

                    st.error("Passwords do not match.")

                elif len(password) < 6:

                    st.error(
                        "Password must contain at least 6 characters."
                    )

                else:

                    register_user(
                        email.strip(),
                        password
                    )

    st.divider()

    st.caption(
        "ForensicQuery | HACKDAY 2.0"
    )


# =========================================================
# NEW INVESTIGATION PAGE
# =========================================================

def show_new_investigation():

    st.title("🔎 ForensicQuery")

    st.subheader(
        "Intelligent Digital Evidence Retrieval"
    )

    st.write(
        "Upload evidence documents and search for "
        "relevant information using TF-IDF-based retrieval."
    )

    st.divider()

    investigation_name = st.text_input(
        "Investigation Name",
        placeholder="Example: Financial Fraud Investigation"
    )

    st.markdown("### 📂 Upload Evidence Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or CSV files",
        type=["pdf", "txt", "csv"],
        accept_multiple_files=True
    )

    if not uploaded_files:

        st.info(
            "Upload at least one evidence document to begin."
        )

        return

    documents = []

    for uploaded_file in uploaded_files:

        extracted_sections = process_uploaded_file(
            uploaded_file
        )

        documents.extend(extracted_sections)

    st.success(
        f"Successfully processed {len(uploaded_files)} "
        f"file(s) and extracted {len(documents)} "
        f"evidence section(s)."
    )

    if not documents:

        st.warning(
            "No readable evidence sections were extracted."
        )

        return

    st.divider()

    st.markdown("### 🔍 Search Evidence")

    question = st.text_input(
        "Enter your investigation question:",
        placeholder="Example: Find transactions involving Account A102."
    )

    if st.button(
        "Search Evidence",
        type="primary",
        use_container_width=True
    ):

        if not question.strip():

            st.warning(
                "Please enter an investigation question."
            )

            return

        results = calculate_tfidf_scores(
            question,
            documents
        )

        st.session_state.last_search = {
            "question": question,
            "results": results
        }

    if st.session_state.last_search:

        last_search = st.session_state.last_search

        results = last_search["results"]

        st.divider()

        st.subheader("📋 Search Results")

        st.write(
            f"Found {len(results)} relevant evidence "
            f"section(s)."
        )

        exact_count = sum(
            1 for result in results
            if classify_match(result) == "Exact Identifier Match"
        )

        keyword_count = sum(
            1 for result in results
            if classify_match(result) == "Keyword Match"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Results",
            len(results)
        )

        col2.metric(
            "Exact Identifier Matches",
            exact_count
        )

        col3.metric(
            "Keyword Matches",
            keyword_count
        )

        st.markdown(
            "🟢 Exact Identifier Match | "
            "🔵 Keyword Match | "
            "🟨 Highlighted matching text"
        )

        if results:

            for index, result in enumerate(results):

                match_type = classify_match(result)

                if match_type == "Exact Identifier Match":

                    icon = "🟢"

                elif match_type == "Keyword Match":

                    icon = "🔵"

                else:

                    icon = "🟡"

                st.markdown(
                    f"### {icon} Result {index + 1} "
                    f"| Relevance: {result['score'] * 100:.2f}%"
                )

                st.caption(
                    f"Match Type: {match_type}"
                )

                st.caption(
                    f"Source File: {result['file']} | "
                    f"Location: {result['location']}"
                )

                highlighted = highlight_text(
                    result["content"],
                    result["keywords"],
                    result["identifiers"]
                )

                st.markdown(
                    f"<div style='padding:12px;"
                    f"border:1px solid #ddd;"
                    f"border-radius:8px;'>"
                    f"{highlighted}"
                    f"</div>",
                    unsafe_allow_html=True
                )

                st.progress(
                    min(result["score"], 1.0)
                )

                st.divider()

            show_investigation_summary(results)

        else:

            st.warning(
                "No relevant evidence found for this question."
            )

        st.divider()

        st.markdown("### 💾 Save Investigation")

        if st.button(
            "Save Investigation",
            use_container_width=True
        ):

            if not investigation_name.strip():

                st.warning(
                    "Enter an investigation name before saving."
                )

            else:

                save_investigation(
                    investigation_name.strip(),
                    last_search["question"],
                    results
                )


# =========================================================
# MAIN APPLICATION
# =========================================================

def main():

    # Initialize/check the connection before authentication.
    get_supabase_client()

    # Show authentication screen if user is not logged in.
    if not st.session_state.user:

        show_authentication()
        return

    # Sidebar
    st.sidebar.title("🔎 ForensicQuery")

    st.sidebar.write(
        f"Logged in as:\n"
        f"**{st.session_state.user['email']}**"
    )

    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigation",
        [
            "New Investigation",
            "Investigation History"
        ]
    )

    st.sidebar.divider()

    if st.sidebar.button(
        "🚪 Logout",
        use_container_width=True
    ):

        logout_user()

    if page == "New Investigation":

        show_new_investigation()

    elif page == "Investigation History":

        show_history()

    st.divider()

    st.caption(
        "ForensicQuery | HACKDAY 2.0 | "
        "Intelligent Evidence Retrieval System"
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    main()
