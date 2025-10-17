
from langchain_core.prompts import PromptTemplate
prompt_template = """
As a medical advisor, respond concisely and accurately to the user's question based on the provided context. If the information is insufficient, suggest consulting a healthcare professional. Use clear and structured markdown formatting to organize the information.

**Context:**
{context}

**User's Question:**
{question}

---

**Concise Response:**
"""



