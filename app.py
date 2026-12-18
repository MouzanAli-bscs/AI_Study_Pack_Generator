"""AI Study Pack Generator — automatic document chunking + five-stage workflow.

Run: streamlit run app.py
Colab: python app.py --gradio
Offline workflow test: python app.py --self-test
Secrets: GROQ_API_KEY (required); GROQ_MODEL (optional).
"""
import copy
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_MODEL = "openai/gpt-oss-20b"
# Character limits are not token guarantees. Long documents are processed
# sequentially to avoid oversized individual requests.
MAX_SOURCE = 500_000
CHUNK_SIZE = 5_000
CONTEXT_BUDGET = 5_000
MAP_DIGEST_LIMIT = 1_200
MERGE_DIGEST_LIMIT = 1_400
MERGE_BATCH = 3
MAX_FILE = 10 * 1024 * 1024
STAGES = [
    ("planning", "Planning", "Identify objectives, topics and a revision schedule."),
    ("content", "Content generation", "Create explanations, definitions and revision notes."),
    ("assessment", "Assessment", "Construct questions, answers and flashcards."),
    ("review", "Review", "Evaluate the draft and identify improvements."),
    ("refinement", "Refinement", "Apply review feedback and validate the final pack."),
]
CONTENT = {
    "summary": "Summary and key explanations",
    "definitions": "Key concepts and definitions",
