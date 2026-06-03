import os
import json
import re
import base64
import requests
import time
from io import BytesIO
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image
import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# =============================
# Hardcoded Configuration (no .env)
# =============================
OLLAMA_HOST = "110.227.253.23"
OLLAMA_PORT = 11434
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
QWEN_MODEL_NAME = "qwen2.5vl:latest"
LLAMA_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_API_KEY = " "  # <-- set here if you use Groq
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_TIMEOUT = 60

# Chroma details
CHROMA_DB_PATH = "chroma_db"
CHROMA_COLLECTION = "vendor_quotations"
EMBEDDING_MODEL = "thenlper/gte-large"  # recommended (better semantic quality)

# Create chroma db dir
os.makedirs(CHROMA_DB_PATH, exist_ok=True)

# Initialize ChromaDB client and embedding function
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_MODEL
)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

# =============================
# Utilities (kept logic compatible with original)
# =============================
def ensure_png_rgb(img: Image.Image) -> Image.Image:
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    return img

def image_to_base64(pil_image: Image.Image) -> str:
    pil_image = ensure_png_rgb(pil_image)
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def http_post_json(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> Tuple[str, str, bool]:
    is_groq = "groq.com" in url
    headers = {"Content-Type": "application/json"}
    if is_groq and GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if is_groq:
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            else:
                content = data.get("message", {}).get("content", "") if "message" in data else ""
            return content.strip(), resp.text, True
        except requests.exceptions.HTTPError as e:
            status_code = getattr(e.response, "status_code", None)
            if is_groq and status_code == 429 and attempt < max_retries:
                time.sleep(5 + attempt * 2)
                continue
            if status_code and 500 <= status_code < 600 and attempt < max_retries:
                time.sleep(3 + attempt * 2)
                continue
            raise RuntimeError(f"{label} failed: {str(e)}")
        except Exception as e:
            raise RuntimeError(f"{label} error: {str(e)}")
    raise RuntimeError(f"{label} failed after retries")

def try_parse_json(text: str) -> Optional[dict]:
    if not text:
        return None
    candidates = [text.strip()]
    fenced = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced])
    if "{" in text and "}" in text:
        start, end = text.find("{"), text.rfind("}")
        if start < end:
            candidates.append(text[start:end+1].strip())
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None

# =============================
# PDF → PIL pages (same as original)
# =============================
def pdf_bytes_to_pil_pages(pdf_bytes: bytes, dpi: int = 300) -> List[Image.Image]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        pages.append(img)
    return pages

# =============================
# OCR with Qwen-VL (kept intact)
# =============================
def extract_text_with_qwen_vl(image: Image.Image) -> str:
    image_b64 = image_to_base64(image)
    prompt = "Transcribe all text in this image exactly as it appears. Include tables, numbers, formatting. Output only raw text."
    payload = {
        "model": QWEN_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64]
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 2048
        }
    }
    try:
        resp = requests.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise ValueError("Empty response from Qwen-VL")
        return content
    except Exception as e:
        raise RuntimeError(f"Qwen-VL OCR failed: {str(e)}")

def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    mime = filename.lower()
    text = ""
    if mime.endswith(".pdf"):
        pages = pdf_bytes_to_pil_pages(file_bytes, dpi=300)
        ocr_texts = []
        for p in pages:
            t = extract_text_with_qwen_vl(p)
            if t:
                ocr_texts.append(t)
        text = "\n".join(ocr_texts).strip()
    else:
        img = Image.open(BytesIO(file_bytes))
        text = extract_text_with_qwen_vl(img).strip()
    return text

# =============================
# Simple chunker for long text
# =============================
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        chunks.append(chunk)
        start = end - overlap
    return [c for c in chunks if c]

# =============================
# RAG: index quotations in Chroma
# =============================
def index_quotations_in_chroma(quotations: Dict[str, str], collection_name: str = CHROMA_COLLECTION):
    try:
        chroma_client.delete_collection(collection_name)
    except Exception:
        pass
    coll = chroma_client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn
    )
    ids = []
    docs = []
    metadatas = []
    for v_idx, (vendor, text) in enumerate(quotations.items()):
        chunks = chunk_text(text, chunk_size=1000, overlap=200)
        for c_idx, chunk in enumerate(chunks):
            ids.append(f"{vendor}__chunk_{c_idx}")
            docs.append(chunk)
            metadatas.append({"vendor": vendor, "chunk_index": c_idx})
    if ids:
        coll.add(ids=ids, documents=docs, metadatas=metadatas)
    return coll

def retrieve_topk_for_vendor(collection, vendor_name: str, query: str, top_k: int = 3) -> List[str]:
    if collection is None:
        return []
    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"vendor": vendor_name}
        )
        retrieved = []
        docs = results.get("documents", [[]])[0]
        for d in docs:
            if d:
                retrieved.append(d)
        return retrieved
    except Exception:
        try:
            results = collection.query(query_texts=[query], n_results=top_k*2)
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            filtered = []
            for doc, meta in zip(docs, metas):
                if meta.get("vendor") == vendor_name:
                    filtered.append(doc)
                    if len(filtered) >= top_k:
                        break
            return filtered
        except Exception:
            return []

# =============================
# Original Analysis function (kept intact)
# =============================
def analyze_quotations_with_exceptions(requirements_text: str, quotations: Dict[str, str]) -> Dict[str, Any]:
    prompt = f"""
You are an expert procurement AI assistant. Analyze vendor quotations against buyer requirements.
### BUYER REQUIREMENTS:
{requirements_text}
### VENDOR QUOTATIONS:
"""
    for vendor_name, quotation_text in quotations.items():
        prompt += f"\n--- {vendor_name} ---\n{quotation_text[:2500]}...\n"
    prompt += """
### ANALYSIS INSTRUCTIONS:
1. For each vendor quotation, first extract: vendor_name (e.g., company name), vendor_email (e.g., contact email), vendor_contact (e.g., phone number if present, otherwise 'N/A').
2. Then extract: product specifications, unit price, total price, delivery time, warranty, payment terms.
3. Compare each quotation against the buyer's requirements.
4. Score each quotation on a scale of 1-10 based on:
   - Price competitiveness
   - Specification match with requirements
   - Delivery timeline
   - Warranty and after-sales service
   - Payment terms favorability
   - Overall value for money
5. Calculate total_score (sum of above, max 60).
6. Detect EXCEPTIONS (flag if):
   - Price is >20% above average or market expectation
   - Missing critical spec (e.g., warranty, delivery date)
   - Delivery timeline exceeds requirement by >30%
   - Payment terms are unfavorable (e.g., 100% advance)
   - Specifications do not match requirements
7. For each exception, provide reason and severity (High/Medium/Low).
### CRITICAL:
- DO NOT TRUNCATE OUTPUT.
- COMPLETE THE ENTIRE JSON OBJECT.
- Use the extracted vendor_name as the key for each vendor in the analysis object if it differs from the placeholder; otherwise keep the placeholder.
### REQUIRED OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "analysis": {{
    "Extracted or Placeholder Vendor Name": {{
      "vendor_name": "extracted name",
      "vendor_email": "extracted email or N/A",
      "vendor_contact": "extracted contact or N/A",
      "extracted_product_specifications": "detailed specs",
      "extracted_unit_price": "value",
      "extracted_total_price": "value",
      "extracted_delivery_time": "value",
      "extracted_warranty": "value",
      "extracted_payment_terms": "value",
      "price_competitiveness": {{"score": 8, "explanation": "string"}},
      "specification_match": {{"score": 9, "explanation": "string"}},
      "delivery_timeline": {{"score": 7, "explanation": "string"}},
      "warranty_service": {{"score": 8, "explanation": "string"}},
      "payment_terms": {{"score": 6, "explanation": "string"}},
      "overall_value": {{"score": 8, "explanation": "string"}},
      "total_score": 46,
      "summary": "string",
      "exceptions": [
        {{"type": "High Price", "reason": "Price 25% above average", "severity": "High"}}
      ]
    }}
  }},
  "recommendation": {{
    "vendor": "Extracted or Placeholder Vendor Name",
    "reason": "string",
    "key_advantages": ["advantage 1"]
  }},
  "exception_summary": "string"
}}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8192,
        "temperature": 0.2,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "Quotation Analysis")
    if not ok:
        raise RuntimeError("Analysis API call failed")
    obj = try_parse_json(content)
    if not obj:
        raise RuntimeError(f"JSON parsing failed. Raw: {content[:1000]}...")
    return obj

# =============================
# Enhanced function to extract all tables from quotation text
# =============================
def extract_table_from_quotation(quotation_text: str) -> List[List[Dict[str, Any]]]:
    prompt = f"""
Extract all quotation tables from the following text as a JSON list of tables, where each table is a list of dictionaries. 
Each dictionary represents a row and must include the exact columns: 'Item No.', 'Description', 'Unit', 'Quantity', 'Quoted Unit Rate', 'Quoted Amount'. 
Group rows into separate tables based on their sections (e.g., different buildings or categories) as they appear in the text. 
Ensure no duplicate rows within each table. 
Preserve exact values as they appear in the text, including numbers and formatting. 
If no tables are found, return an empty list. Output only the JSON list of tables.
Text:
{quotation_text[:8000]}...
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8192,
        "temperature": 0.1,
    }
    content, _, ok = http_post_json(GROQ_URL, payload, "Table Extraction")
    if not ok:
        return []
    try:
        obj = json.loads(content)
        if isinstance(obj, list) and all(isinstance(table, list) and all(isinstance(row, dict) for row in table) for table in obj):
            # Remove duplicates within each table
            unique_tables = []
            for table in obj:
                unique_rows = []
                seen = set()
                for row in table:
                    if all(key in row for key in ['Item No.', 'Description', 'Unit', 'Quantity', 'Quoted Unit Rate', 'Quoted Amount']):
                        row_tuple = tuple((k, str(v)) for k, v in sorted(row.items()))
                        if row_tuple not in seen:
                            seen.add(row_tuple)
                            unique_rows.append(row)
                if unique_rows:
                    unique_tables.append(unique_rows)
            return unique_tables
    except Exception:
        return []
    return []

# =============================
# FastAPI App
# =============================
app = FastAPI(title="AI Procurement Assistant API", version="1.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://192.168.1.31:5174", "http://localhost:5174"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalysisInput(BaseModel):
    requirements_url: str
    quotation_urls: List[str]

@app.post("/analyze")
def analyze(input: AnalysisInput):
    try:
        # Download requirements
        req_response = requests.get(input.requirements_url)
        req_response.raise_for_status()
        req_bytes = req_response.content
        req_fname = input.requirements_url.split('/')[-1]

        # Extract requirements text
        requirements_text = extract_text_from_file(req_bytes, req_fname)
        if not requirements_text.strip():
            raise ValueError("Failed to extract text from requirements file")

        # Download quotations
        quotations_raw = {}
        vendor_urls = {}
        quote_files = []
        for i, url in enumerate(input.quotation_urls):
            quote_response = requests.get(url)
            quote_response.raise_for_status()
            b = quote_response.content
            fn = url.split('/')[-1]
            quote_files.append((fn, b))
            vendor_key = f"Vendor {i+1}"
            vendor_urls[vendor_key] = url

        # Extract quotation texts
        for i, (fn, b) in enumerate(quote_files):
            vendor_key = f"Vendor {i+1}"
            txt = extract_text_from_file(b, fn)
            if txt.strip():
                quotations_raw[vendor_key] = txt

        if not quotations_raw:
            raise ValueError("No quotations could be extracted")

        # RAG Settings (hardcoded as in original, but using defaults)
        top_k = 3
        chunk_size = 1000
        chunk_overlap = 200

        # Indexing quotations in ChromaDB
        try:
            chroma_client.delete_collection(CHROMA_COLLECTION)
        except Exception:
            pass
        collection = chroma_client.create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=embedding_fn
        )
        ids = []
        docs = []
        metas = []
        for vname, text in quotations_raw.items():
            chks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
            for idx, c in enumerate(chks):
                ids.append(f"{vname}__{idx}")
                docs.append(c)
                metas.append({"vendor": vname, "chunk_index": idx})
        if ids:
            collection.add(ids=ids, documents=docs, metadatas=metas)

        # Retrieving top chunks per vendor
        quotations_for_prompt = {}
        for vendor in quotations_raw.keys():
            query_text = requirements_text[:2000]
            try:
                results = collection.query(query_texts=[query_text], n_results=top_k*2)
                docs = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                selected = []
                for doc, meta in zip(docs, metas):
                    if meta.get("vendor") == vendor:
                        selected.append(doc)
                        if len(selected) >= top_k:
                            break
                if len(selected) < top_k:
                    vendor_chunks = [d for d, m in zip(docs, metas) if m.get("vendor") == vendor]
                    selected = vendor_chunks[:top_k] if vendor_chunks else chunk_text(quotations_raw[vendor], chunk_size=chunk_size, overlap=chunk_overlap)[:top_k]
            except Exception:
                selected = chunk_text(quotations_raw[vendor], chunk_size=chunk_size, overlap=chunk_overlap)[:top_k]
            quotations_for_prompt[vendor] = "\n".join(selected) if selected else quotations_raw[vendor][:2500]

        # Calling analysis model
        analysis_result = analyze_quotations_with_exceptions(requirements_text, quotations_for_prompt)

        best_vendor_name = analysis_result.get("recommendation", {}).get("vendor", "")
        best_vendor_url = vendor_urls.get(best_vendor_name, "")

        enhanced_response = {
            "best_vendor": {
                "name": best_vendor_name,
                "url": best_vendor_url
            },
            "vendor_urls": vendor_urls,
            **analysis_result
        }

        # Detailed Vendor Tables
        extracted_tables = {}
        for vendor, text in quotations_raw.items():
            tables = extract_table_from_quotation(text)
            # Label tables as Table 1, Table 2, etc.
            table_dict = {}
            for i, table in enumerate(tables, 1):
                table_dict[f"Table {i}"] = table
            extracted_tables[vendor] = table_dict

        # Summary of Costs and Terms
        analysis = analysis_result.get("analysis", {})
        summary_data = []
        for vendor, details in analysis.items():
            row = {
                "Vendor": vendor,
                "Cost Summary": details.get("extracted_total_price", "N/A"),
                "Terms Summary": f"Payment: {details.get('extracted_payment_terms', 'N/A')} | Warranty: {details.get('extracted_warranty', 'N/A')} | Delivery: {details.get('extracted_delivery_time', 'N/A')}"
            }
            summary_data.append(row)

        # Search Prices on Internet
        search_links = {}
        for vendor, details in analysis.items():
            product_specs = details.get("extracted_product_specifications", "")
            if product_specs != "N/A" and "service" not in product_specs.lower():
                search_query = f"{product_specs} price"
                search_links[vendor] = f"https://www.google.com/search?q={requests.utils.quote(search_query)}"

        # Update vendor_urls to include extracted vendor_name
        updated_vendor_urls = {}
        for vendor_key, url in vendor_urls.items():
            vendor_name = analysis.get(vendor_key, {}).get("vendor_name", vendor_key)
            updated_vendor_urls[vendor_key] = {
                "Company Name": vendor_name,
                "URL": url
            }

        # Compile response
        response = {
            "recommendation": enhanced_response['best_vendor'],
            "full_analysis": {k: enhanced_response[k] for k in ("analysis", "recommendation", "exception_summary")},
            "detailed_vendor_tables": extracted_tables,
            "summary_of_costs_and_terms": summary_data,
            "search_prices_links": search_links
        }

        return response

    except Exception as e:
        return {"error": str(e)}