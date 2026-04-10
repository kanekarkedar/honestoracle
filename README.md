# ⚖️ The Honest Oracle: Self-Verifying RAG Pipeline

### Architecting Factuality in LLM Systems
Hallucinations are the primary barrier to production-ready AI. **The Honest Oracle** is a proof-of-concept system that mitigates hallucinations not through better "prompting," but through **System Architecture**. 

It implements a **Generator-Evaluator pattern** that uses a high-parameter LLM for synthesis and a specialized, low-parameter Natural Language Inference (NLI) model for mathematical fact-checking.

---

## 🚀 Key Features
- **Structured Output (JSON):** Leverages the `Instructor` library and `Pydantic` to force the LLM to adhere to a strict schema at the logits level.
- **Generator-Evaluator Architecture:** Uses **Llama 3.2** as the Generator and **DeBERTa-v3** as the Verifier.
- **NLI-Based Entailment:** Rather than asking the LLM if it's "sure," the system uses a Cross-Encoder model to calculate if the generated answer is logically entailed by the source document.
- **Hardware Optimized:** Designed to run locally on an **RTX 3080 Ti**, utilizing CUDA acceleration and optimized VRAM management.

---

## 🛠️ The Tech Stack
- **Language:** Python 3.12
- **LLM Engine:** [Ollama](https://ollama.com/) (Running Llama 3.2)
- **Validation:** [Instructor](https://github.com/jxnl/instructor) + [Pydantic](https://docs.pydantic.dev/)
- **Fact-Checking:** [HuggingFace Transformers](https://huggingface.co/docs/transformers/index) (Cross-Encoder/NLI-DeBERTa-v3-small)
- **UI Framework:** [Streamlit](https://streamlit.io/)

---

## 📐 How It Works

1. **The Retrieval:** The system ingests a source document (Context).
2. **The Generation:** The user asks a question. Llama 3.2 generates an answer and is *required* to provide an exact word-for-word quote from the text.
3. **The Verification:** The DeBERTa model takes the `Context` and the `Answer` and calculates a logic score:
    - **Entailment (Green):** The claim is mathematically supported by the text.
    - **Contradiction (Red):** The claim violates the source text (Hallucination).
    - **Neutral (Yellow):** The claim is not explicitly supported or denied.

---

## 📦 Local Setup & Installation

### 1. Prerequisites
- Install [Ollama](https://ollama.com/)
- Run `ollama run llama3.2`

### 2. Environment Configuration
To prevent C-Drive bloat, this project routes large model weights to a secondary drive:
```powershell
# Set these in your System Environment Variables
OLLAMA_MODELS = "E:\AI_Models\Ollama"
HF_HOME = "E:\AI_Models\HuggingFace"


### 3. Installation

### Run this code on your terminal - Bash:
git clone https://github.com/your-username/HonestOracle.git
cd HonestOracle
pip install instructor pydantic transformers torch openai streamlit
python -m streamlit run app.py      ### makes the app run


### 4. DeBERTa part

https://huggingface.co/cross-encoder/nli-deberta-v3-small 


