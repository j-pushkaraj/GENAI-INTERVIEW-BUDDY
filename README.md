<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:4c1d95,50:7c3aed,100:ec4899&height=210&section=header&text=GENAI%20INTERVIEW%20BUDDY&fontSize=38&fontColor=ffffff&fontAlignY=38&desc=Privacy-First%20Offline%20Technical%20Interview%20Practice%20Studio&descAlignY=60&descSize=17&animation=fadeIn" width="100%" alt="GENAI-INTERVIEW-BUDDY Banner" />
  <p>
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=16&duration=3000&pause=1000&color=C084FC&center=true&vCenter=true&width=760&height=34&lines=100%25+Offline+Privacy-First+Interview+Studio+via+Ollama;12+Engineering+Roles+and+60%2B+Topics+in+Descriptive+or+MCQ+Mode;Strict-JSON+Scoring+with+Cliche+and+Duplicate+Suppression" alt="Animated Highlights" />
  </p>


  <br />

  <!-- Tech Stack Badges -->
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Flask-3.1.2-4C1D95?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
    <img src="https://img.shields.io/badge/Ollama-llama3.2%20Local%20LLM-7C3AED?style=for-the-badge&logo=ollama&logoColor=white" alt="Ollama" />
    <img src="https://img.shields.io/badge/Tailwind%20CSS-CDN%20Dark%20UI-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" alt="Tailwind CSS" />
    <img src="https://img.shields.io/badge/100%25%20Offline-Privacy%20First-EC4899?style=for-the-badge&logo=letsencrypt&logoColor=white" alt="Offline Privacy First" />
  </p>

  <!-- GitHub Dynamic Badges -->
  <p>
    <img src="https://img.shields.io/github/stars/j-pushkaraj/GENAI-INTERVIEW-BUDDY?style=for-the-badge&color=4c1d95&logo=github" alt="GitHub Stars" />
    <img src="https://img.shields.io/github/forks/j-pushkaraj/GENAI-INTERVIEW-BUDDY?style=for-the-badge&color=7c3aed&logo=github" alt="GitHub Forks" />
    <img src="https://img.shields.io/github/repo-size/j-pushkaraj/GENAI-INTERVIEW-BUDDY?style=for-the-badge&color=a855f7" alt="Repo Size" />
    <img src="https://img.shields.io/github/last-commit/j-pushkaraj/GENAI-INTERVIEW-BUDDY?style=for-the-badge&color=ec4899" alt="Last Commit" />
  </p>

  <!-- Quick Anchor Nav Bar -->
  <p>
    <a href="#overview"><strong>Overview</strong></a> •
    <a href="#features"><strong>Features</strong></a> •
    <a href="#architecture"><strong>Architecture</strong></a> •
    <a href="#tech-stack"><strong>Tech Stack</strong></a> •
    <a href="#getting-started"><strong>Getting Started</strong></a> •
    <a href="#structure"><strong>Structure</strong></a> •
    <a href="#api-endpoints"><strong>API Endpoints</strong></a>
  </p>
</div>

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="overview"></a>
## 🌟 Overview

**GENAI-INTERVIEW-BUDDY** is a **100% local, privacy-first GenAI interview practice studio** built with **Flask**, **Tailwind CSS**, and **Ollama (`llama3.2`)**. Designed for engineering students, freshers, and career switchers, it generates role- and topic-tailored technical interview questions, grades descriptive answers with structured feedback, and drills scenario-based MCQs — **completely offline** with zero cloud API keys or external data sharing.

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="features"></a>
## ✨ Key Features

| Feature | Highlights |
| :--- | :--- |
| 🎯 **12 Target Roles & 60+ Subjects** | Covers 12 engineering roles (QA, Frontend, Backend, Full Stack, Data Science, ML, Cyber Security, DevOps, Cloud) across 11 structured subject groups including Core CS, AI/ML, SQL, Aptitude, and HR. |
| 📝 **Descriptive Q&A + Structured Grading** | Generates spoken/written-style questions adapted to role and difficulty (`easy`, `medium`, `hard`), then evaluates candidate answers in strict JSON: **Score (1–10)**, **Strengths**, **Improvements**, and a **Model Answer**. |
| ✅ **Scenario-Based MCQ Drills** | Synthesizes 4-option (`A–D`) real-world application MCQs with instant correctness grading and detailed explanations for why the answer holds. |
| 🔄 **Anti-Repetition & Quality Filtering** | Tracks session history on the client and enforces backend `difflib.SequenceMatcher` near-duplicate rejection (`threshold = 0.8`), banned textbook-cliché filtering, and up to 6 retry passes with safe fallback. |
| 🛡️ **Resilient LLM Output Parsing** | Custom `try_parse_json()` parser cleanly strips Markdown code fences and extracts embedded JSON blocks so malformed LLM prose never crashes the practice flow. |
| 🎨 **Difficulty-Adaptive Ambient UI** | Dark glassmorphic Tailwind interface featuring living CSS gradients that subtly shift color palette and tempo across `easy`, `medium`, and `hard` modes. |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="architecture"></a>
## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Browser["Browser Client (Jinja2 + Tailwind CSS)"]
        Setup["Session Config (/)\nRole, Subject, Mode, Difficulty"]
        Studio["Practice Studio (/practice)\nDescriptive + MCQ Cards"]
        Mem["In-Session Question History\n(askedDescriptive / askedMcq)"]
    end

    subgraph FlaskServer["Flask Backend (app.py)"]
        GenQ["POST /api/generate-question"]
        EvalA["POST /api/feedback"]
        GenMCQ["POST /api/generate-mcq"]
        Guard["Deduplication & JSON Guard\n(SequenceMatcher + Ban Filter + try_parse_json)"]
    end

    subgraph LocalAI["Local Inference Engine"]
        Ollama["Ollama Server\nhttp://localhost:11434/api/generate\nModel: llama3.2"]
    end

    Setup -->|GET /practice?role=...andsubject=...| Studio
    Studio <--> Mem
    Studio -->|Prompt + History| GenQ
    Studio -->|Question + User Answer| EvalA
    Studio -->|Topic + MCQ History| GenMCQ

    GenQ --> Ollama
    EvalA --> Ollama
    GenMCQ --> Guard
    Guard -->|Up to 6 Retries| Ollama
    Ollama -->|JSON / Text Response| Guard
    Guard -->|Verified MCQ Payload| Studio
    Ollama -->|Structured Score and Feedback| EvalA
    EvalA --> Studio
    GenQ --> Studio

    style Browser fill:#f5f3ff,stroke:#4c1d95,stroke-width:2px,color:#2e1065
    style FlaskServer fill:#faf5ff,stroke:#7c3aed,stroke-width:2px,color:#3b0764
    style LocalAI fill:#fdf2f8,stroke:#ec4899,stroke-width:2px,color:#831843
    style Guard fill:#ede9fe,stroke:#6d28d9,stroke-width:2px,color:#2e1065
    style Ollama fill:#fce7f3,stroke:#db2777,stroke-width:2px,color:#831843
```

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend Server** | ![Flask](https://img.shields.io/badge/Flask-3.1.2-4C1D95?style=flat-square&logo=flask&logoColor=white) ![Werkzeug](https://img.shields.io/badge/Werkzeug-3.1.3-6D28D9?style=flat-square) | Web routing and JSON REST API endpoints |
| **Local AI Engine** | ![Ollama](https://img.shields.io/badge/Ollama-llama3.2-7C3AED?style=flat-square&logo=ollama&logoColor=white) ![Requests](https://img.shields.io/badge/Requests-2.32.5-9333EA?style=flat-square) | Fully local, non-streaming LLM inference over `localhost:11434` |
| **Similarity & Parsing** | ![Python](https://img.shields.io/badge/Python-difflib%20%26%20json-3776AB?style=flat-square&logo=python&logoColor=white) | `SequenceMatcher` duplicate suppression & resilient JSON extraction |
| **Frontend & Styling** | ![Jinja2](https://img.shields.io/badge/Jinja2-3.1.6-B41717?style=flat-square&logo=jinja&logoColor=white) ![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-CDN-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white) | Responsive dark glassmorphic UI with difficulty-mood living gradients |
| **Client Interactivity** | ![JavaScript](https://img.shields.io/badge/JavaScript-Fetch%20API-F7DF1E?style=flat-square&logo=javascript&logoColor=black) | Asynchronous question generation, scoring UI, mode toggling & session memory |

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="getting-started"></a>
## 🚀 Getting Started

### Prerequisites
- **Python 3.10+**
- **Ollama** installed locally ([ollama.com](https://ollama.com/))

### 1. Pull & Start the Local LLM
```bash
ollama pull llama3.2
ollama serve
```
*(Ensure Ollama is reachable at `http://localhost:11434`.)*

### 2. Clone the Repository
```bash
git clone https://github.com/j-pushkaraj/GENAI-INTERVIEW-BUDDY.git
cd GENAI-INTERVIEW-BUDDY
```

### 3. Set Up Virtual Environment & Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate      # macOS / Linux
# venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 4. Run the App
```bash
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser, pick your **Role**, **Subject**, **Practice Mode** (`Descriptive`, `MCQ`, or `Both`), and **Difficulty**, and start practicing offline.

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="structure"></a>
## 📂 Project Structure

```text
GENAI-INTERVIEW-BUDDY/
├── app.py                  # Flask server, Ollama client, JSON parser, similarity guard & API routes
├── requirements.txt        # Pinned Python dependencies (Flask 3.1.2, Requests 2.32.5, Jinja2 3.1.6)
├── README.md               # Project documentation
├── .gitignore              # Git ignore rules
└── templates/
    ├── base.html           # Master layout with difficulty-reactive living gradients & glow chrome
    ├── index.html          # Role, subject (60+ topics), mode & difficulty selector
    └── practice.html       # Interactive Descriptive + MCQ workspace & client-side Fetch controller
```

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

<a id="api-endpoints"></a>
## 🔌 Routes & Supported Domains

<details>
<summary><strong>Click to expand REST API Endpoints & Domain Coverage</strong></summary>

### HTTP & API Endpoints

| Route | Method | Request / Query Params | Response |
| :--- | :--- | :--- | :--- |
| `/` | `GET` | — | Renders `index.html` session configuration studio |
| `/practice` | `GET` | `role`, `subject`, `difficulty`, `mode` (`descriptive` / `mcq` / `both`) | Renders `practice.html` tailored to the selected session parameters |
| `/api/generate-question` | `POST` | JSON: `{ role, difficulty, subject, previous_questions }` | `{ "question": "..." }` |
| `/api/feedback` | `POST` | JSON: `{ role, subject, question, answer }` | `{ "score": 1-10, "strengths": "...", "improvements": "...", "model_answer": "..." }` |
| `/api/generate-mcq` | `POST` | JSON: `{ role, difficulty, subject, previous_questions }` | `{ "question": "...", "options": {"A":..,"B":..,"C":..,"D":..}, "correct_answer": "A", "explanation": "..." }` |

### Covered Subject Groups (`templates/index.html`)
- **Software Testing (Manual & Automation):** SDLC/STLC, Test Design, Bug Lifecycle, Selenium, TestNG/JUnit, Postman API Testing
- **Core CS & Programming:** C, C++, Java, Python, DSA, OOP, OS, DBMS, Computer Networks, COA, Software Engineering, TOC
- **AI, ML & Data Science:** Supervised/Unsupervised ML, Deep Learning, NLP, Computer Vision, RL, AI Ethics, Statistics, EDA, SQL, Big Data
- **Cyber Security & IT:** Network Security, Cryptography, OWASP, Ethical Hacking, Forensics, Cloud, Distributed Systems, DevOps, ITIL
- **Frontend, Aptitude & HR:** HTML/CSS, JS Core & Async, React & Hooks, Tailwind CSS, Quantitative/Logical Aptitude, Puzzles, Behavioral HR

</details>

<div align="center">
  <img src="https://raw.githubusercontent.com/j-pushkaraj/j-pushkaraj/main/assets/divider.svg?v=3" width="100%" alt="" />
</div>

## 👤 Author

<div align="center">
  <strong>Pushkaraj Joshi</strong><br />
  <a href="https://github.com/j-pushkaraj">
    <img src="https://img.shields.io/badge/GitHub-j--pushkaraj-7c3aed?style=for-the-badge&logo=github&logoColor=white" alt="Pushkaraj Joshi GitHub" />
  </a>

  <br /><br />
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:4c1d95,50:7c3aed,100:ec4899&height=110&section=footer" width="100%" alt="GENAI-INTERVIEW-BUDDY Footer" />
</div>
