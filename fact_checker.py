import os
os.environ['HF_HOME'] = r'E:\AI_Models\HuggingFace'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import instructor
from openai import OpenAI
from pydantic import BaseModel, Field
from transformers import pipeline
import torch

# 1. Setup the Local LLM (Ollama)
# CHANGED: Mode.MD_JSON is much more reliable for Llama 3.2
client = instructor.patch(
    OpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama", 
    ),
    mode=instructor.Mode.MD_JSON,
)

# 2. Setup the Evaluator Model
print("Loading Evaluator Model to GPU...")
nli_evaluator = pipeline(
    "text-classification", 
    model="cross-encoder/nli-deberta-v3-small",
    device=0 if torch.cuda.is_available() else -1
)

# 3. Define the Structured Output
class FactCheckedAnswer(BaseModel):
    answer: str = Field(description="A concise answer based on the text.")
    exact_quote: str = Field(description="The exact sentence from the text that supports the answer.")

# 4. The Data
document_context = """
Acme Corp's Q3 revenue was $4.2 million, a 15% decrease from Q2. 
The CEO, Jane Doe, stated this was due to supply chain issues in Taiwan. 
The company plans to open a new factory in Ohio by 2026.
"""

question = "Why did Acme Corp lose money in Q3, and where are they building a factory next year?"

print(f"\nUSER QUESTION: {question}")
print("Generating Answer (Llama 3.2)...")

# 5. The Generator
# CHANGED: Added max_retries and a clearer system prompt
response = client.chat.completions.create(
    model="llama3.2",
    response_model=FactCheckedAnswer,
    max_retries=3,
    messages=[
        {
            "role": "system", 
            "content": (
                "You are a factual assistant. Use the provided text to fill in the required fields. "
                "Do not explain the schema, just provide the data in the requested JSON format."
            )
        },
        {"role": "user", "content": f"Text: {document_context}\n\nQuestion: {question}"},
    ],
)

# 6. The Evaluator
eval_result = nli_evaluator({"text": document_context, "text_pair": response.answer})

# Logic to handle model output labels
if isinstance(eval_result, list):
    label = eval_result[0]['label']
else:
    label = eval_result['label']

print("\n--- RESULTS ---")
print(f"LLM Answer: {response.answer}")
print(f"Supporting Quote: \"{response.exact_quote}\"")

# DeBERTa-v3-small labels: LABEL_0 (contradiction), LABEL_1 (neutral), LABEL_2 (entailment)
if label == "LABEL_2":
    print("\n✅ FACT-CHECK: PASSED")
else:
    print("\n🚨 FACT-CHECK: FAILED (Hallucination Detected)")
    print(f"Reason: Logic model returned {label}")