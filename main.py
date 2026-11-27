from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import json
import requests
import streamlit as st
import fitz  # PyMuPDF
from math import sqrt

# ---------------- CONFIGURATION ----------------

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.2:3b"
EMBED_MODEL = "nomic-embed-text"

st.set_page_config(
    page_title="Intelligent PDF Learning Assistant",
    page_icon="📚",
    layout="wide"
)

# ---------------- OLLAMA FUNCTIONS ----------------

def ollama_embed(texts):
    """Generate local embeddings using Ollama."""

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": ["search_document: " + text for text in texts]
        },
        timeout=180
    )

    response.raise_for_status()
    return response.json()["embeddings"]


def ollama_generate(prompt):
    """Generate a response using local Llama model."""

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert educational PDF assistant. "
                        "Answer using only the supplied document context. "
                        "Do not invent facts or page references."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.2}
        },
        timeout=300
    )

    response.raise_for_status()
    return response.json()["message"]["content"]


# ---------------- PDF PROCESSING ----------------

def extract_pdf(uploaded_file):
    """Extract text from PDF and preserve page numbers."""

    pdf = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text").strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    pdf.close()
    return pages


def create_chunks(pages, chunk_size=900, overlap=150):
    """Split PDF text into manageable chunks."""

    chunks = []

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            chunks.append({
                "text": text[start:end],
                "page": page["page"]
            })

            if end == len(text):
                break

            start = end - overlap

    return chunks


# ---------------- DOCUMENT RETRIEVAL ----------------

def cosine_similarity(a, b):
    """Calculate cosine similarity between two vectors."""

    dot = sum(x * y for x, y in zip(a, b))

    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))

    if not norm_a or not norm_b:
        return 0

    return dot / (norm_a * norm_b)


def retrieve_relevant_chunks(question, chunks, embeddings):
    """Retrieve the most relevant PDF chunks."""

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": ["search_query: " + question]
        },
        timeout=120
    )

    response.raise_for_status()

    query_embedding = response.json()["embeddings"][0]

    scored_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        score = cosine_similarity(query_embedding, embedding)

        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    return [item[1] for item in scored_chunks[:5]]


# ---------------- MCQ GENERATION ----------------


def generate_mcqs(relevant_chunks, number_of_questions=5):

    context = "\n\n".join(
        f"Page {chunk['page']}: {chunk['text']}"
        for chunk in relevant_chunks
    )

    prompt = f"""
    You are an expert educational question paper generator.

    Use ONLY the following PDF content:

    {context}

    Generate EXACTLY {number_of_questions} different
    multiple-choice questions.

    Requirements:
    - Each question must have four options: A, B, C and D.
    - Only one option must be correct.
    - Questions must be meaningful and educational.
    - Avoid duplicate questions.
    - Provide a clear explanation.
    - Include the actual PDF page number.
    - Do not invent facts.

    Return ONLY valid JSON in this structure:

    {{
      "questions": [
        {{
          "question": "Question text",
          "choices": {{
            "A": "Option A",
            "B": "Option B",
            "C": "Option C",
            "D": "Option D"
          }},
          "correct_answer": "A",
          "reason": "Explanation",
          "page": 1
        }}
      ]
    }}

    Return exactly {number_of_questions} questions.
    """

    result = ollama_generate(prompt)
    data = json.loads(result)

    questions = data["questions"]

    if len(questions) < number_of_questions:
        raise ValueError(
            f"Only {len(questions)} questions generated. "
            f"Please try again."
        )

    for item in questions:
        if not all(k in item for k in [
            "question", "choices", "correct_answer",
            "reason", "page"
        ]):
            raise ValueError("Incomplete question generated.")

        if set(item["choices"]) != {"A", "B", "C", "D"}:
            raise ValueError("Invalid MCQ options.")

        if item["correct_answer"] not in ["A", "B", "C", "D"]:
            raise ValueError("Invalid answer key.")

    return questions[:number_of_questions]


def create_question_pdf(questions, filename="AI_Question_Paper.pdf"):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#17365D"),
        fontSize=19,
        spaceAfter=12
    )

    question_style = ParagraphStyle(
        "Question",
        parent=styles["Heading3"],
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7
    )

    body_style = styles["BodyText"]

    story = []

    story.append(Paragraph(
        "INTELLIGENT PDF LEARNING ASSISTANT",
        title_style
    ))

    story.append(Paragraph(
        "AI-Generated Multiple Choice Question Paper",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        f"Total Questions: {len(questions)}",
        body_style
    ))

    story.append(Paragraph(
        "Instructions: Choose the correct option for each question.",
        body_style
    ))

    story.append(Spacer(1, 18))

    # Question paper section
    for index, item in enumerate(questions, start=1):

        elements = [
            Paragraph(
                f"Q{index}. {item['question']}",
                question_style
            )
        ]

        for option, text in item["choices"].items():
            elements.append(
                Paragraph(
                    f"<b>{option}.</b> {text}",
                    body_style
                )
            )
            elements.append(Spacer(1, 5))

        elements.append(
            Paragraph(
                f"<i>Source: PDF Page {item['page']}</i>",
                styles["Italic"]
            )
        )

        elements.append(Spacer(1, 12))

        story.append(KeepTogether(elements))

    # Answer key section
    story.append(PageBreak())

    story.append(Paragraph(
        "ANSWER KEY & EXPLANATIONS",
        title_style
    ))

    for index, item in enumerate(questions, start=1):

        answer = item["correct_answer"]
        correct_option = item["choices"][answer]

        story.append(Paragraph(
            f"Question {index}: {answer}. {correct_option}",
            question_style
        ))

        story.append(Paragraph(
            f"Explanation: {item['reason']}",
            body_style
        ))

        story.append(Spacer(1, 12))

    doc.build(story)

    buffer.seek(0)
    return buffer.getvalue()



# ---------------- STREAMLIT INTERFACE ----------------


st.title("📚 Intelligent PDF Learning Assistant")

st.markdown(
    "### AI-Powered Document Analysis & Assessment"
)

with st.sidebar:

    st.header("Document Upload")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    number_of_questions = st.selectbox(
        "Number of Questions",
        [5, 10, 15],
        index=0
    )

if uploaded_file is None:

    st.info("Upload a PDF to generate your question paper.")

else:

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Generate Question Paper", type="primary"):

        try:

            with st.spinner("Extracting PDF content..."):

                pages = extract_pdf(uploaded_file)

                if not pages:
                    st.error("No readable text found in PDF.")
                    st.stop()

                chunks = create_chunks(pages)

            with st.spinner("Creating document embeddings..."):

                embeddings = []

                for i in range(0, len(chunks), 16):

                    batch = chunks[i:i + 16]

                    embeddings.extend(
                        ollama_embed(
                            [chunk["text"] for chunk in batch]
                        )
                    )

            with st.spinner("Finding relevant PDF content..."):

                relevant_chunks = retrieve_relevant_chunks(
                    "Find diverse important topics and concepts "
                    "suitable for creating educational MCQs.",
                    chunks,
                    embeddings
                )

            with st.spinner(
                f"Llama is generating {number_of_questions} questions..."
            ):

                questions = generate_mcqs(
                    relevant_chunks,
                    number_of_questions
                )

            st.session_state["questions"] = questions

            st.success(
                f"{len(questions)} questions generated successfully!"
            )

        except Exception as e:

            st.error(f"Error: {str(e)}")
            st.exception(e)


# Display generated questions
if "questions" in st.session_state:

    questions = st.session_state["questions"]

    st.divider()

    st.header("📝 Generated Question Paper")

    for index, item in enumerate(questions, start=1):

        with st.container(border=True):

            st.subheader(
                f"Question {index}: {item['question']}"
            )

            for option, text in item["choices"].items():

                st.write(f"**{option}.** {text}")

            with st.expander("View Correct Answer & Explanation"):

                answer = item["correct_answer"]

                st.success(
                    f"Correct Answer: {answer}. "
                    f"{item['choices'][answer]}"
                )

                st.write(item["reason"])

                st.caption(
                    f"Source PDF Page: {item['page']}"
                )

    # Generate downloadable PDF
    pdf_data = create_question_pdf(questions)

    st.divider()

    st.download_button(
        label="📥 Download Question Paper (PDF)",
        data=pdf_data,
        file_name="AI_Generated_Question_Paper.pdf",
        mime="application/pdf",
        type="primary"
    )
