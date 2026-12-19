import streamlit as st
import pandas as pd
from pypdf import PdfReader
from io import BytesIO
import re
import math
import html
from collections import Counter

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="ForensicQuery",
    page_icon="🔎",
    layout="wide"
)

# =====================================================
# TEXT PROCESSING
# =====================================================
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "to", "from", "in", "on", "at", "by",
    "for", "and", "or", "with", "as", "this",
    "that", "find", "all", "involving",
    "account", "accounts", "ip", "address"
}


def tokenize(text):
    words = re.findall(r"\b[a-zA-Z0-9.]+\b", text.lower())
    return [word for word in words if word not in STOP_WORDS]


# =====================================================
# IDENTIFIER EXTRACTION
# =====================================================
def extract_identifiers(text):
    patterns = [
        r"\b[A-Z]{1,5}\d+\b",
        r"\b\d{1,3}(?:\.\d{1,3}){3}\b"
    ]

    identifiers = set()

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        identifiers.update(item.lower() for item in matches)

    return identifiers


# =====================================================
# TF-IDF SEARCH ENGINE
# =====================================================
def search_evidence(documents, question):

    tokenized_docs = [tokenize(doc) for doc in documents]
    query_tokens = tokenize(question)

    if not documents:
        return []

    total_docs = len(documents)
    document_frequency = Counter()

    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    idf = {
        word: math.log(
            (total_docs + 1) / (document_frequency[word] + 1)
        ) + 1
        for word in document_frequency
    }

    query_counts = Counter(query_tokens)
    query_vector = {}

    for word, count in query_counts.items():

        if word in idf:
            query_vector[word] = (
                count / max(len(query_tokens), 1)
            ) * idf[word]

    query_norm = math.sqrt(
        sum(value ** 2 for value in query_vector.values())
    )

    query_identifiers = extract_identifiers(question)
    scores = []

    for index, tokens in enumerate(tokenized_docs):

        frequencies = Counter(tokens)
        total_words = len(tokens)

        if total_words == 0:
            scores.append(0)
            continue

        document_vector = {
            word: (count / total_words) * idf[word]
            for word, count in frequencies.items()
        }

        doc_norm = math.sqrt(
            sum(value ** 2 for value in document_vector.values())
        )

        dot_product = sum(
            value * query_vector.get(word, 0)
            for word, value in document_vector.items()
        )

        if doc_norm and query_norm:
            similarity = dot_product / (doc_norm * query_norm)
        else:
            similarity = 0

        document_identifiers = extract_identifiers(documents[index])

        matched_identifiers = (
            query_identifiers & document_identifiers
        )

        identifier_bonus = min(
            len(matched_identifiers) * 0.5, 0.8
        )

        matched_keywords = set(query_tokens) & set(tokens)

        if query_identifiers and not matched_identifiers:

            if len(matched_keywords) < 2:
                scores.append(0)
                continue

        final_score = min(
            similarity + identifier_bonus, 1.0
        )

        scores.append(final_score)

    return scores


# =====================================================
# MATCH CLASSIFICATION
# =====================================================
def classify_match(document, question):

    query_identifiers = extract_identifiers(question)
    document_identifiers = extract_identifiers(document)

    exact_matches = (
        query_identifiers & document_identifiers
    )

    query_words = set(tokenize(question))
    document_words = set(tokenize(document))

    matched_keywords = query_words & document_words

    if exact_matches:

        return (
            "Exact Identifier Match",
            sorted(exact_matches),
            sorted(matched_keywords)
        )

    return (
        "Keyword Match",
        [],
        sorted(matched_keywords)
    )


# =====================================================
# EVIDENCE HIGHLIGHTING
# =====================================================
def highlight_evidence(document, keywords, identifiers):

    terms = sorted(
        set(keywords + identifiers),
        key=len,
        reverse=True
    )

    escaped_document = html.escape(document)

    if not terms:
        return escaped_document

    safe_terms = [
        html.escape(term) for term in terms
    ]

    pattern = re.compile(
        "(" + "|".join(
            re.escape(term) for term in safe_terms
        ) + ")",
        re.IGNORECASE
    )

    return pattern.sub(
        r'<mark style="background-color:#ffe66d;'
        r'padding:2px 4px;border-radius:3px;">\1</mark>',
        escaped_document
    )


# =====================================================
# DOCUMENT PROCESSING
# =====================================================
def process_document(file):

    extracted_data = []

    file_name = file.name
    file_extension = file_name.split(".")[-1].lower()

    try:

        if file_extension == "pdf":

            pdf_reader = PdfReader(file)

            for page_number, page in enumerate(pdf_reader.pages):

                text = page.extract_text()

                if text and text.strip():

                    extracted_data.append({
                        "filename": file_name,
                        "location": f"Page {page_number + 1}",
                        "content": text.strip()
                    })

        elif file_extension == "txt":

            text = file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

            sections = re.split(
                r"\n\s*\n",
                text
            )

            for index, section in enumerate(sections):

                if section.strip():

                    extracted_data.append({
                        "filename": file_name,
                        "location": f"Section {index + 1}",
                        "content": section.strip()
                    })

        elif file_extension == "csv":

            df = pd.read_csv(
                BytesIO(file.getvalue())
            )

            for index, row in df.iterrows():

                row_text = " ".join(
                    str(value) for value in row.values
                )

                extracted_data.append({
                    "filename": file_name,
                    "location": f"Row {index + 2}",
                    "content": row_text
                })

    except Exception as error:

        st.error(
            f"Error processing {file_name}: {error}"
        )

    return extracted_data


# =====================================================
# INVESTIGATION SUMMARY HELPERS
# =====================================================
def extract_transactions(evidence_items):
    """
    Extract explicitly stated account-to-account transfers
    with dates and transaction IDs.
    """

    transactions = []
    seen = set()

    transfer_pattern = re.compile(
        r"(?:On\s+)?"
        r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
        r".*?transaction\s+ID\s+([A-Z0-9-]+)"
        r".*?transferred\s+₹\s*([\d,]+)"
        r"\s+from\s+Account\s+([A-Z]\d+)"
        r"\s+to\s+Account\s+([A-Z]\d+)",
        re.IGNORECASE
    )

    received_pattern = re.compile(
        r"(?:On\s+)?"
        r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
        r".*?transaction\s+ID\s+([A-Z0-9-]+)"
        r".*?Account\s+([A-Z]\d+)"
        r"\s+received\s+₹\s*([\d,]+)"
        r"\s+from\s+Account\s+([A-Z]\d+)",
        re.IGNORECASE
    )

    for item in evidence_items:

        content = item["content"]

        # Explicit transfer statements
        for date, txn_id, amount, sender, recipient in (
            transfer_pattern.findall(content)
        ):

            key = txn_id.upper()

            if key not in seen:

                seen.add(key)

                transactions.append({

                    "date": date,

                    "transaction_id": txn_id.upper(),

                    "from": sender.upper(),

                    "to": recipient.upper(),

                    "amount": int(
                        amount.replace(",", "")
                    ),

                    "source": (
                        f'{item["filename"]} — '
                        f'{item["location"]}'
                    )
                })

        # Explicit received statements
        for date, txn_id, recipient, amount, sender in (
            received_pattern.findall(content)
        ):

            key = txn_id.upper()

            if key not in seen:

                seen.add(key)

                transactions.append({

                    "date": date,

                    "transaction_id": txn_id.upper(),

                    "from": sender.upper(),

                    "to": recipient.upper(),

                    "amount": int(
                        amount.replace(",", "")
                    ),

                    "source": (
                        f'{item["filename"]} — '
                        f'{item["location"]}'
                    )
                })

    return transactions


# =====================================================
# INVESTIGATION SUMMARY
# =====================================================
def show_investigation_summary(relevant_items, question):

    transactions = extract_transactions(
        relevant_items
    )

    query_accounts = {

        identifier.upper()

        for identifier in extract_identifiers(question)

        if re.fullmatch(
            r"[A-Z]{1,5}\d+",
            identifier,
            re.IGNORECASE
        )
    }

    st.divider()

    st.subheader("🧾 Investigation Summary")

    st.caption(
        "Automatically compiled from the evidence sections "
        "retrieved for this search. This is a summary of "
        "evidence, not a finding of guilt or wrongdoing."
    )

    if query_accounts:

        st.write(
            "**Account identifier(s) in query:** "
            + ", ".join(sorted(query_accounts))
        )

    if transactions:

        total_amount = sum(
            tx["amount"] for tx in transactions
        )

        senders = {
            tx["from"] for tx in transactions
        }

        recipients = {
            tx["to"] for tx in transactions
        }

        all_accounts = senders | recipients

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Transfers identified",
            len(transactions)
        )

        col2.metric(
            "Total identified transfer value",
            f"₹{total_amount:,.0f}"
        )

        col3.metric(
            "Accounts involved",
            len(all_accounts)
        )

        # Transaction table
        st.markdown(
            "**Identified account transfers**"
        )

        transaction_df = pd.DataFrame([

            {
                "Date": tx["date"],

                "Transaction ID": tx["transaction_id"],

                "From": tx["from"],

                "To": tx["to"],

                "Amount": f'₹{tx["amount"]:,.0f}',

                "Evidence source": tx["source"]
            }

            for tx in transactions
        ])

        st.dataframe(
            transaction_df,
            use_container_width=True,
            hide_index=True
        )

        # Account list
        st.markdown("**Accounts identified in transfers**")

        st.write(
            ", ".join(sorted(all_accounts))
        )

    else:

        st.info(
            "No clearly worded account-to-account transfer "
            "was found in the retrieved evidence. "
            "The summary does not infer a transaction."
        )

    # Investigation flags
    suspicious_items = [

        item

        for item in relevant_items

        if re.search(
            r"\bsuspicious\b|\bfraudulent\b|\bunauthori[sz]ed\b",
            item["content"],
            re.IGNORECASE
        )
    ]

    st.markdown(
        "**Investigation flags mentioned in retrieved evidence**"
    )

    if suspicious_items:

        for item in suspicious_items:

            st.warning(
                f'Flag mentioned in evidence: '
                f'{item["filename"]} — '
                f'{item["location"]}. '
                f'Review the source excerpt above.'
            )

    else:

        st.write(
            "No explicit suspicious-activity wording "
            "was found in these results."
        )


# =====================================================
# APPLICATION HEADER
# =====================================================
st.title("🔎 ForensicQuery")

st.subheader(
    "AI-Powered Evidence Retrieval System"
)

st.write(
    "Upload multiple documents and search for relevant "
    "evidence using natural-language questions."
)

st.divider()


# =====================================================
# DOCUMENT UPLOAD
# =====================================================
st.header("📂 Upload Evidence Documents")

uploaded_files = st.file_uploader(

    "Upload PDF, TXT or CSV files",

    type=["pdf", "txt", "csv"],

    accept_multiple_files=True
)


# =====================================================
# PROCESS UPLOADED DOCUMENTS
# =====================================================
all_evidence = []

if uploaded_files:

    with st.spinner(
        "Processing uploaded documents..."
    ):

        for uploaded_file in uploaded_files:

            evidence = process_document(
                uploaded_file
            )

            all_evidence.extend(evidence)

    if all_evidence:

        st.success(
            f"Successfully processed "
            f"{len(uploaded_files)} file(s) and "
            f"extracted {len(all_evidence)} "
            f"evidence section(s)."
        )

    else:

        st.warning(
            "No readable evidence found."
        )

st.divider()


# =====================================================
# SEARCH EVIDENCE
# =====================================================
st.header("🔍 Search Evidence")

question = st.text_input(

    "Enter your investigation question:",

    placeholder=(
        "Example: Find transactions involving Account A102"
    )
)


if st.button(
    "Search Evidence",
    type="primary"
):

    if not uploaded_files:

        st.warning(
            "Please upload documents first."
        )

    elif not all_evidence:

        st.warning(
            "No searchable evidence is available."
        )

    elif not question.strip():

        st.warning(
            "Please enter an investigation question."
        )

    else:

        documents = [
            item["content"]
            for item in all_evidence
        ]

        with st.spinner(
            "Searching evidence..."
        ):

            similarities = search_evidence(
                documents,
                question
            )

        ranked_indices = sorted(

            range(len(similarities)),

            key=lambda index: similarities[index],

            reverse=True
        )

        relevant_results = [

            index

            for index in ranked_indices

            if similarities[index] > 0
        ]

        st.divider()

        st.subheader(
            "📋 Search Results"
        )

        if not relevant_results:

            st.info(
                "No relevant evidence found. "
                "Try different keywords or identifiers."
            )

        else:

            exact_count = 0
            keyword_count = 0

            for index in relevant_results:

                match_type, _, _ = classify_match(

                    all_evidence[index]["content"],

                    question
                )

                if match_type == "Exact Identifier Match":

                    exact_count += 1

                else:

                    keyword_count += 1

            st.success(
                f"Found {len(relevant_results)} "
                f"relevant evidence section(s)."
            )

            # Match metrics
            metric_columns = st.columns(

                sum(
                    count > 0
                    for count in [
                        exact_count,
                        keyword_count
                    ]
                )
            )

            metric_index = 0

            if exact_count:

                metric_columns[metric_index].metric(
                    "🟢 Exact Identifier Matches",
                    exact_count
                )

                metric_index += 1

            if keyword_count:

                metric_columns[metric_index].metric(
                    "🔵 Keyword Matches",
                    keyword_count
                )

            st.markdown(
                "🟨 **Highlighted matching text**"
            )

            relevant_items = []

            # Display evidence results
            for rank, index in enumerate(
                relevant_results,
                start=1
            ):

                result = all_evidence[index]

                relevant_items.append(result)

                score = similarities[index] * 100

                match_type, identifiers, keywords = (
                    classify_match(
                        result["content"],
                        question
                    )
                )

                badge = (

                    "🟢 Exact Identifier Match"

                    if match_type == "Exact Identifier Match"

                    else "🔵 Keyword Match"
                )

                with st.expander(

                    f"Result {rank} | "
                    f"Relevance: {score:.2f}% | "
                    f"{match_type}"
                ):

                    st.markdown(
                        f"**Match Type:** {badge}"
                    )

                    st.write(
                        f'**Source File:** {result["filename"]}'
                    )

                    st.write(
                        f'**Location:** {result["location"]}'
                    )

                    st.write(
                        "**Matched Identifiers:**"
                    )

                    st.write(

                        ", ".join(identifiers)

                        if identifiers

                        else "No exact identifier match."
                    )

                    st.write(
                        "**Matched Keywords:**"
                    )

                    st.write(

                        ", ".join(keywords)

                        if keywords

                        else "No ordinary keyword matches."
                    )

                    st.write(
                        "**Evidence Content:**"
                    )

                    highlighted = highlight_evidence(

                        result["content"],

                        keywords,

                        identifiers
                    )

                    st.markdown(
                        highlighted,
                        unsafe_allow_html=True
                    )

                    st.write(
                        f"**Relevance Score:** {score:.2f}%"
                    )

                    st.progress(
                        min(
                            max(similarities[index], 0),
                            1
                        )
                    )

            # Investigation summary
            show_investigation_summary(
                relevant_items,
                question
            )


# =====================================================
# FOOTER
# =====================================================
st.divider()

st.markdown(

    """
    <div style="text-align:center;color:gray;">
        ForensicQuery | Evidence Retrieval System | HackDay 2.0
    </div>
    """,

    unsafe_allow_html=True
)
