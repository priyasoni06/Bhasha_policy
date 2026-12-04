import os
import uuid
from flask import jsonify
from werkzeug.utils import secure_filename

# --- 1. RAG Pipeline Imports ---
from rag.pdf_loader import extract_text_from_pdf
from rag.chunker import chunk_text
from rag.embeddings import create_vector_db

from agents.analyze_agent import run_analyze_agent

UPLOAD_FOLDER = 'uploads'

def process_upload(file):
    """
    Controller Logic: Secures the file, saves it locally, and kicks off the RAG ingestion.
    """
    try:
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
        
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        file.save(filepath)
        
        # ---------------------------------------------------------
        # 2. The RAG Pipeline
        # ---------------------------------------------------------
        print(f"Initiating RAG pipeline for {filename}...")
        
        documents = extract_text_from_pdf(filepath)
        chunks = chunk_text(documents)
        vectorstore = create_vector_db(chunks) 
        
        # ---------------------------------------------------------
        # 3. Dynamic UI Generation (Eager Loading)
        # ---------------------------------------------------------
        print("Extracting sample text for Analyze Agent...")
        # Grab the text from the first 5 chunks (plenty of info for summary & evidence)
        sample_text = "\n".join([chunk.page_content for chunk in chunks[:5]])
        
        # Run the agent to get the JSON dictionary (PASS THE FILENAME HERE)
        ui_data = run_analyze_agent(sample_text, filename_hint=filename)

        # --- Dynamic fallbacks (handles both snake_case and camelCase keys) ---
        if isinstance(ui_data, dict):
            clean_name = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
            total_pages = len(documents)

            for key, val in list(ui_data.items()):
                if not val or str(val).strip().lower() == "not specified":
                    k_lower = key.lower()
                    if any(w in k_lower for w in ["name", "title", "plan"]):
                        ui_data[key] = clean_name
                    elif "page" in k_lower:
                        ui_data[key] = total_pages
                    else:
                        ui_data[key] = "See Policy Schedule"

            # Ensure page count is populated under common frontend key names
            for page_key in ["pages", "page_count", "pageCount", "total_pages", "totalPages"]:
                if page_key not in ui_data or not ui_data[page_key]:
                    ui_data[page_key] = total_pages

        return jsonify({
            'status': 'success',
            'message': f'Policy document "{filename}" successfully processed and vectorized!',
            'filename': filename,
            'analysis': ui_data
        }), 200
        
        
    except Exception as e:
        print(f"Error during upload processing: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Failed to process upload: {str(e)}'
        }), 500

    