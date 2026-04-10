import os
import torch
import instructor
import streamlit as st
from openai import OpenAI
from pydantic import BaseModel, Field
from transformers import pipeline

# --- ENVIRONMENT SETUP ---
# Note: Ensure this path exists on your machine or update via your README
os.environ['HF_HOME'] = r'E:\AI_Models\HuggingFace'

# --- UI CONFIGURATION ---
st.set_page_config(
    page_title="The Honest Oracle", 
    page_icon="⚖️", 
    layout="wide"
)

# --- DATA MODELS ---
class FactCheckedAnswer(BaseModel):
    """Structured output for the LLM to ensure we get an answer and a citation."""
    answer: str = Field(description="A concise answer based strictly on the text.")
    exact_quote: str = Field(description="The exact sentence from the text that supports the answer.")

# --- MODEL INITIALIZATION ---
@st.cache_resource
def load_systems():
    """Initializes the LLM client and the NLI verification pipeline."""
    # Patch OpenAI to interface with Ollama's local server
    client = instructor.patch(
        OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"), 
        mode=instructor.Mode.MD_JSON
    )
    
    # Check for GPU availability
    device = 0 if torch.cuda.is_available() else -1
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Mode"
    
    # Load DeBERTa for Natural Language Inference (NLI)
    evaluator = pipeline(
        "text-classification", 
        model="cross-encoder/nli-deberta-v3-small", 
        device=device
    )
    
    return client, evaluator, gpu_name

# Initialize models and get hardware info
client, nli_evaluator, hardware_info = load_systems()

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ System Status")
    st.success(f"**Hardware:** {hardware_info}")
    st.info("**Generator:** Llama 3.2 (via Ollama)")
    st.info("**Verifier:** DeBERTa-v3-Small")
    st.markdown("---")
    st.markdown("""
    ### How it works:
    1. **Llama 3.2** generates an answer.
    2. **DeBERTa** performs a Cross-Encoder check.
    3. The system labels the result as **Entailment** (True), **Neutral**, or **Contradiction** (False).
    """)

# --- MAIN UI ---
st.title("⚖️ The Honest Oracle")
st.markdown("A self-verifying RAG system that detects its own hallucinations.")
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Input Context")
    context = st.text_area(
        "Source Document:", 
        value="Acme Corp's Q3 revenue was $4.2 million, a 15% decrease from Q2. The CEO, Jane Doe, stated this was due to supply chain issues in Taiwan. The company plans to open a new factory in Ohio by 2026.", 
        height=200
    )
    question = st.text_input(
        "Ask a question:", 
        value="What was Acme Corp's Q3 revenue?"
    )
    run_button = st.button("Generate & Verify", type="primary")

with col2:
    st.subheader("Results & Verification")
    
    if run_button:
        with st.spinner("Llama is thinking & DeBERTa is checking..."):
            try:
                # 1. Generation Phase
                response = client.chat.completions.create(
                    model="llama3.2",
                    response_model=FactCheckedAnswer,
                    messages=[
                        {"role": "system", "content": "Answer using ONLY the text provided. Be concise and accurate."},
                        {"role": "user", "content": f"Text: {context}\nQuestion: {question}"}
                    ]
                )
                
                # 2. Verification Phase
                eval_result = nli_evaluator({"text": context, "text_pair": response.answer})
                
                # Handle pipeline output format (list vs dict)
                top_result = eval_result[0] if isinstance(eval_result, list) else eval_result
                label = str(top_result['label']).lower()
                score = top_result['score']

                # 3. Display Results
                st.markdown(f"**AI Answer:**")
                st.info(response.answer)
                st.caption(f"**Source Quote:** \"{response.exact_quote}\"")
                
                st.markdown("---")

                # Verification Logic
                # DeBERTa-v3-small labels: label_0 (contradiction), label_1 (neutral), label_2 (entailment)
                if "entailment" in label or "label_2" in label:
                    st.success(f"✅ **FACT-CHECK PASSED** ({score:.2%} confidence)")
                    st.write("The verification model confirmed this answer is logically derived from the source.")
                    st.balloons()
                elif "contradiction" in label or "label_0" in label:
                    st.error(f"🚨 **FACT-CHECK FAILED** ({score:.2%} confidence)")
                    st.write("The system detected a contradiction or a hallucination.")
                else:
                    st.warning(f"⚠️ **NEUTRAL / UNCERTAIN** ({score:.2%} confidence)")
                    st.write("The document provides some context, but doesn't explicitly prove this claim.")

                # Raw Debug Info
                with st.expander("View Verification Log"):
                    st.json(top_result)
            
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.light_blue("Awaiting input... Click 'Generate & Verify' to begin.")