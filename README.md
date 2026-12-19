# 🔎 ForensicQuery
### Intelligent Evidence Retrieval System

ForensicQuery is a document-based evidence retrieval application designed to help investigators search, identify, and review relevant information from digital evidence documents.

It allows users to upload evidence files and enter investigation-related queries. The system retrieves relevant evidence sections, identifies exact account identifier matches, highlights matching text, and generates an investigation summary.

## 🚀 Features

- **Multiple File Formats:** Upload PDF, TXT, and CSV evidence files.
- **Evidence Extraction:** Extracts text and organizes it into searchable evidence sections.
- **Intelligent Search:** Uses text-based similarity matching to retrieve relevant evidence.
- **Exact Identifier Matching:** Identifies account IDs and other matching identifiers.
- **Keyword Matching:** Finds evidence containing relevant investigation keywords.
- **Highlighted Results:** Highlights matching text within retrieved evidence.
- **Investigation Summary:** Summarizes relevant findings and identified information.
- **Transaction Information:** Extracts supported transaction details from evidence text.

## 🛠️ Technology Stack

- Python
- Streamlit
- Pandas
- PyPDF
- Scikit-learn (if used by the application)

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/pranjalikale241/ForensicQuery.git
cd ForensicQuery
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📖 How to Use

1. Open ForensicQuery.
2. Upload evidence documents in PDF, TXT, or CSV format.
3. Enter an investigation-related search query.
4. Review the retrieved evidence sections.
5. Examine exact identifier matches and highlighted text.
6. Review the investigation summary.

## ⚠️ Limitations

- Search results depend on the quality and structure of the uploaded evidence.
- Similarity scores represent textual relevance, not proof of wrongdoing.
- Transaction extraction supports recognized text patterns and may not identify every transaction format.
- Summaries are based on retrieved evidence sections and may not represent the entire investigation.

## 🔐 Disclaimer

ForensicQuery is an evidence retrieval and review support tool. It does not establish guilt, determine legal liability, or replace professional forensic investigation.

All retrieved information should be independently verified by qualified investigators.

## 👩‍💻 Project

**Developed for:** HACKDAY 2.0

**GitHub Repository:** https://github.com/pranjalikale241/ForensicQuery
