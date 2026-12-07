# Intelligent PDF Learning Assistant 

An AI-powered application that analyzes PDF documents and generates multiple-choice questions (MCQs) using locally running AI models.

## Project Overview

The Intelligent PDF Learning Assistant is designed to make studying easier by automatically extracting information from PDF documents and generating practice questions based on their content.

The application uses Streamlit for its user interface and Ollama to run AI models locally, reducing dependency on paid cloud-based AI APIs.

## Key Features 

- Upload and process PDF documents.
- Extract text from PDF files.
- Divide extracted content into smaller text chunks.
- Generate text embeddings for semantic retrieval.
- Retrieve relevant document content using cosine similarity.
- Generate multiple-choice questions using an AI language model.
- Display generated questions and their answer information.
- Generate downloadable PDF question papers, where supported by the application.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| PyMuPDF | PDF text extraction |
| Requests | HTTP communication with Ollama |
| ReportLab | PDF generation |
| Ollama | Local AI model runtime |

## AI Models

**1. Llama 3.2 3B**
- Model identifier: `llama3.2:3b`
- Used for generating questions, answer options and explanations.

**2. Nomic Embed Text**
- Model identifier: `nomic-embed-text`
- Used for converting document text into numerical embeddings.

## Project Architecture

1. PDF Upload – The user uploads a PDF document.
2. Text Extraction – PyMuPDF extracts text from the document.
3. Text Chunking – Extracted content is divided into smaller sections.
4. Embedding Generation – Nomic Embed Text converts text chunks into vectors.
5. Similarity Search – Cosine similarity identifies relevant content.
6. Question Generation – Llama 3.2 generates questions using retrieved content.
7. Output – Generated questions are displayed in the application and can be exported as a PDF where implemented.

## Prerequisites

- Python installed on your computer.
- Ollama installed and running.
- Required AI models downloaded through Ollama.

Download Ollama: https://ollama.com/

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/fungrosurya0001-glitch!/Intelligent-PDF-Learning-Assistant.git
```

**2. Navigate to the project directory**

```bash
cd Intelligent-PDF-Learning-Assistant
```

**3. Create a virtual environment**

```bash
python -m venv venv
```

**4. Activate the virtual environment (Windows)**

```powershell
.\venv\Scripts\Activate.ps1
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Download the required AI models**

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

**7. Run the application**

```bash
python -m streamlit run main.py
```

The application will open in your web browser.

## Local API Integration

The application communicates with Ollama through its local REST API.

- `/api/embed` – Generates text embeddings.
- `/api/chat` – Generates AI responses and questions.
- `/api/tags` – Checks available local models.

Default local API address:

`http://localhost:11434`

No OpenAI API key is required by this local implementation.

## Project Structure

```text
Intelligent-PDF-Learning-Assistant/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── screenshots/
    └── application.png
```

## Future Improvements

- Support for additional document formats.
- Improved question diversity and difficulty levels.
- More advanced document retrieval.
- Support for additional local language models.
- Enhanced question-paper customization.

## Acknowledgement

This project was developed by adapting and modifying an existing open-source AI project. The implementation was subsequently customized to use locally hosted AI models through Ollama.

Original repository: https://github.com/tylerprogramming/ai

## Author

**Suryansh Singh Sengar**

B.Tech – Computer Science and Engineering

## License

Refer to the original project's license and applicable third-party licenses before redistributing adapted code.
