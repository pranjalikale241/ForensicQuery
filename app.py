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

MIN_RELEVANCE_SCORE = 0.08


# =====================================================
# TEXT PROCESSING
# =====================================================
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "of", "to", "from", "in", "on", "at", "by",
    "for", "and", "or", "with", "as", "this",
    "that", "find", "all", "involving",
    "account", "accounts", "ip", "address",
    "show", "me", "what", "which", "who",
    "about", "related", "give", "details"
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
    if not documents:
        return []

    tokenized_docs = [tokenize(doc) for doc in documents]
    query_tokens = tokenize(question)

    if not query_tokens:
        return [0.0] * len(documents)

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
            scores.append(0.0)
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
            similarity = 0.0

        document_identifiers = extract_identifiers(documents[index])
        matched_identifiers = query_identifiers & document_identifiers

        identifier_bonus = min(
            len(matched_identifiers) * 0.5,
            0.8
        )

        matched_keywords = set(query_tokens) & set(tokens)

        # If the query contains an identifier but the document
        # does not contain it, require at least two keyword matches.
        if query_identifiers and not matched_identifiers:
            if len(matched_keywords) < 2:
                scores.append(0.0)
                continue

        final_score = min(similarity + identifier_bonus, 1.0)
        scores.append(final_score)

    return scores


# =====================================================
# MATCH CLASSIFICATION
# =====================================================
def classify_match(document, question):
    query_identifiers = extract_identifiers(question)
    document_identifiers = extract_identifiers(document)

    exact_matches = query_identifiers & document_identifiers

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

    safe_terms = [html.escape(term) for term in terms]

    pattern = re.compile(
        "(" + "|".join(re.escape(term) for term in safe_terms) + ")",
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

    file_extension = file_name.rsplit(".", 1)[-1].lower()

    try:

        # PDF PROCESSING
        if file_extension == "pdf":

            pdf_reader = PdfReader(file)

            if pdf_reader.is_encrypted:
                st.warning(
                    f"{file_name}: Password-protected PDF cannot be processed."
                )
                return []

            for page_number, page in enumerate(pdf_reader.pages):

                text = page.extract_text()

                if text and text.strip():
                    extracted_data.append({
                        "filename": file_name,
                        "location": f"Page {page_number + 1}",
                        "content": text.strip()
                    })

            if not extracted_data:
                st.warning(
                    f"{file_name}: No selectable text was found. "
                    "This may be a scanned PDF and requires OCR."
                )

        # TXT PROCESSING
        elif file_extension == "txt":

            text = file.getvalue().decode(
                "utf-8-sig",
                errors="ignore"
            )

            sections = re.split(r"\n\s*\n", text)

            for index, section in enumerate(sections):

                if section.strip():
                    extracted_data.append({
                        "filename": file_name,
                        "location": f"Section {index + 1}",
                        "content": section.strip()
                    })

            if not extracted_data:
                st.warning(f"{file_name}: The text file is empty.")

        # CSV PROCESSING
        elif file_extension == "csv":

            df = pd.read_csv(
                BytesIO(file.getvalue()),
                encoding="utf-8-sig"
            )

            if df.empty:
                st.warning(f"{file_name}: The CSV file contains no data.")
                return []

            df = df.fillna("")

            for index, row in df.iterrows():

                row_parts = []

                for column, value in row.items():

                    if str(value).strip():
                        row_parts.append(f"{column}: {value}")

                row_text = " | ".join(row_parts)

                if row_text.strip():

                    extracted_data.append({
                        "filename": file_name,
                        "location": f"Row {index + 2}",
                        "content": row_text
                    })

            if not extracted_data:
                st.warning(f"{file_name}: No readable CSV rows found.")

    except Exception as error:

        st.error(
            f"Error processing {file_name}: {error}"
        )

    return extracted_data


# =====================================================
# TRANSACTION EXTRACTION
# =====================================================
def extract_transactions(evidence_items):
    """
    Extract explicitly stated account-to-account transfers.
    Does not infer transactions from incomplete information.
    """

    transactions = []
    seen = set()

    currency = r"(?:₹|Rs\.?|INR)\s*"
    amount_pattern = r"([\d,]+(?:\.\d{1,2})?)"

    transfer_pattern = re.compile(
        r"\btransferred\s+"
        + currency + amount_pattern
        + r"\s+from\s+Account\s+([A-Z]\d+)"
        + r"\s+to\s+Account\s+([A-Z]\d+)",
        re.IGNORECASE
    )

    received_pattern = re.compile(
        r"\bAccount\s+([A-Z]\d+)"
        r"\s+received\s+"
        + currency + amount_pattern
        + r"\s+from\s+Account\s+([A-Z]\d+)",
        re.IGNORECASE
    )

    def add_transaction(sender, recipient, amount, item):

        sender = sender.upper()
        recipient = recipient.upper()

        numeric_amount = float(amount.replace(",", ""))

        key = (
            sender,
            recipient,
            numeric_amount
        )

        if key not in seen:

            seen.add(key)

            transactions.append({
                "from": sender,
                "to": recipient,
                "amount": numeric_amount,
                "source": (
                    f'{item["filename"]} — {item["location"]}'
                )
            })

    for item in evidence_items:

        content = item["content"]

        # Example:
        # transferred ₹50,000 from Account A102 to Account B205

        for amount, sender, recipient in transfer_pattern.findall(content):

            add_transaction(
                sender,
                recipient,
                amount,
                item
            )

        # Example:
        # Account B205 received ₹20,000 from Account D410

        for recipient, amount, sender in received_pattern.findall(content):

            add_transaction(
                sender,
                recipient,
                amount,
                item
            )

    return transactions


# =====================================================
# INVESTIGATION SUMMARY
# =====================================================
def show_investigation_summary(relevant_items, question):

    transactions = extract_transactions(relevant_items)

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
        "Automatically compiled from retrieved evidence sections. "
        "This is an evidence summary, not a finding of guilt or wrongdoing."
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

        accounts_involved = set()

        for tx in transactions:
            accounts_involved.add(tx["from"])
            accounts_involved.add(tx["to"])

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Transfers identified",
            len(transactions)
        )

        col2.metric(
            "Total identified transfer value",
            f"₹{total_amount:,.2f}"
        )

        col3.metric(
            "Accounts involved",
            len(accounts_involved)
        )

        st.markdown("**Identified account transfers**")

        transaction_df = pd.DataFrame([
            {
                "From": tx["from"],
                "To": tx["to"],
                "Amount": f'₹{tx["amount"]:,.2f}',
                "Evidence source": tx["source"]
            }
            for tx in transactions
        ])

        st.dataframe(
            transaction_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No clearly worded account-to-account transfer was found "
            "in the retrieved evidence. The summary does not infer "
            "a transaction."
        )

    suspicious_items = [
        item for item in relevant_items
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
                f'{item["filename"]} — {item["location"]}. '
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
    "TF-IDF-Based Intelligent Evidence Retrieval System"
)

st.write(
    "Upload multiple evidence documents and search for relevant "
    "information using natural-language questions. "
    "Review matching evidence with its original source and location."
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

    with st.spinner("Processing uploaded documents..."):

        for uploaded_file in uploaded_files:

            evidence = process_document(uploaded_file)
            all_evidence.extend(evidence)

    if all_evidence:

        st.success(
            f"Successfully processed {len(uploaded_files)} file(s) "
            f"and extracted {len(all_evidence)} evidence section(s)."
        )

    else:

        st.warning(
            "No readable evidence was extracted from the uploaded files."
        )

st.divider()


# =====================================================
# SEARCH EVIDENCE
# =====================================================
st.header("🔍 Search Evidence")

question = st.text_input(
    "Enter your investigation question:",
    placeholder="Example: Find transactions involving Account A102"
)


if st.button("Search Evidence", type="primary"):

    if not uploaded_files:

        st.warning("Please upload documents first.")

    elif not all_evidence:

        st.warning("No searchable evidence is available.")

    elif not question.strip():

        st.warning("Please enter an investigation question.")

    else:

        documents = [
            item["content"]
            for item in all_evidence
        ]

        with st.spinner("Searching evidence..."):

            similarities = search_evidence(
                documents,
                question
            )

        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda index: similarities[index],
            reverse=True
        )

        # Keep exact identifier matches.
        # For keyword-only matches, apply a minimum score.
        relevant_results = []

        for index in ranked_indices:

            score = similarities[index]

            match_type, identifiers, keywords = classify_match(
                all_evidence[index]["content"],
                question
            )

            if match_type == "Exact Identifier Match":

                relevant_results.append(index)

            elif (
                score >= MIN_RELEVANCE_SCORE
                and len(keywords) >= 1
            ):

                relevant_results.append(index)

        st.divider()
        st.subheader("📋 Search Results")

        if not relevant_results:

            st.info(
                "Insufficient matching evidence was found for this query. "
                "Try another identifier or more specific keywords."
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
                f"Found {len(relevant_results)} relevant evidence section(s)."
            )

            # Match count metrics
            metric_columns = st.columns(
                sum(
                    count > 0
                    for count in [exact_count, keyword_count]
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

            st.caption(
                "The relevance score is a ranking indicator generated "
                "by the search algorithm. It is not a probability "
                "or a measure of factual certainty."
            )

            relevant_items = []

            for rank, index in enumerate(
                relevant_results,
                start=1
            ):

                result = all_evidence[index]

                relevant_items.append(result)

                score = similarities[index] * 100

                match_type, identifiers, keywords = classify_match(
                    result["content"],
                    question
                )

                if match_type == "Exact Identifier Match":

                    badge = "🟢 Exact Identifier Match"

                else:

                    badge = "🔵 Keyword Match"

                with st.expander(
                    f"Result {rank} | "
                    f"Relevance Score: {score:.2f}% | "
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

                    st.write("**Matched Identifiers:**")

                    st.write(
                        ", ".join(identifiers)
                        if identifiers
                        else "No exact identifier match."
                    )

                    st.write("**Matched Keywords:**")

                    st.write(
                        ", ".join(keywords)
                        if keywords
                        else "No ordinary keyword matches."
                    )

                    st.write("**Evidence Content:**")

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
                        f"**Retrieval Relevance Score:** {score:.2f}%"
                    )

                    st.progress(
                        min(max(similarities[index], 0), 1)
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