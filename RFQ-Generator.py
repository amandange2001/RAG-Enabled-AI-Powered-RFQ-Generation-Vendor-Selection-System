import os
import json
import re
import base64
import requests
import time
from io import BytesIO
from typing import Dict, Any, List, Optional, Tuple
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import fitz  # PyMuPDF
from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as ReportLabImage, KeepInFrame
from reportlab.lib import colors
from reportlab.lib.units import inch
from fastapi.middleware.cors import CORSMiddleware
from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT, TA_JUSTIFY
from datetime import datetime

# Load environment variables
load_dotenv()

# =============================
# Configuration
# =============================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "110.227.253.23")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", 11434))
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"
QWEN_MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen2.5vl:latest")

LLAMA_MODEL_NAME = os.getenv("LLAMA_MODEL_NAME", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions")

DB_HOST = os.getenv("DB_HOST", "110.227.253.23")
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_NAME = "Vendor_Management_System"
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "root")

DEFAULT_TIMEOUT = 1000

app = FastAPI(title="AI Procurement Assistant API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================
# Utilities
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

def http_post_json(url: str, payload: dict, label: str, timeout: int = DEFAULT_TIMEOUT, max_retries=3) -> tuple:
    is_groq = "groq.com" in url
    headers = {"Content-Type": "application/json"}
    if is_groq and GROQ_API_KEY:
        headers["Authorization"] = f"Bearer {GROQ_API_KEY}"

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "") if is_groq else \
                     data.get("message", {}).get("content", "") if "message" in data else ""
            return content.strip(), resp.text, True
        except requests.exceptions.HTTPError as e:
            status_code = resp.status_code
            if is_groq:
                if status_code == 429:
                    retry_after = 10
                    error_data = resp.json().get("error", {})
                    message = error_data.get("message", "")
                    if "Please try again in" in message:
                        try:
                            retry_after = float(message.split("again in ")[1].split("s")[0]) + 1
                        except: pass
                    if attempt < max_retries:
                        time.sleep(retry_after)
                        continue
                elif status_code == 500 and attempt < max_retries:
                    time.sleep(5 + attempt * 3)
                    continue
            raise HTTPException(status_code=500, detail=f"{label} failed: {str(e)}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"{label} error: {str(e)}")
    raise HTTPException(status_code=500, detail=f"{label} failed after retries")

def try_parse_json(text: str) -> Optional[dict]:
    if not text: return None
    candidates = [text.strip()]
    fenced = re.findall(r"```json\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend([blk.strip() for blk in fenced])
    if "{" in text and "}" in text:
        start, end = text.find("{"), text.rfind("}")
        if start < end: candidates.append(text[start:end+1].strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict): return obj
        except: continue
    return None

# =============================
# PDF to PIL pages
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
# OCR with Qwen-VL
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
        raise HTTPException(status_code=500, detail=f"Qwen-VL OCR failed: {str(e)}")

def extract_text_from_file(file_bytes: bytes, filename: str) -> Tuple[str, List[Image.Image]]:
    mime = filename.lower()
    text = ""
    pages = []
    if mime.endswith(".pdf"):
        pages = pdf_bytes_to_pil_pages(file_bytes, dpi=300)
        ocr_texts = []
        for p in pages:
            t = extract_text_with_qwen_vl(p)
            if t: ocr_texts.append(t)
        text = "\n".join(ocr_texts).strip()
    else:
        img = Image.open(BytesIO(file_bytes))
        pages = [img]
        text = extract_text_with_qwen_vl(img).strip()
    return text, pages

def extract_document_elements(pages: List[Image.Image]) -> Dict[str, Any]:
    elements = {
        'company_name': '',
        'contact': '',
        'project': '',
        'location': '',
        'date': '',
        'footer': '',
        'logo': None,
        'stamp': None,
        'tables': []
    }
    if pages:
        first_page = pages[0]
        image_b64 = image_to_base64(first_page)
        prompt = """
Analyze this document page.
- Extract company name if present.
- Extract contact information (phone, email, address) if present.
- Extract project name if present.
- Extract location if present.
- Extract date if present.
- Extract footer text if present.
- Is there a company logo? If yes, describe its approximate location (e.g., top-left, top-center, top-right) and size.
- Is there an authorized stamp or signature? If yes, describe its location (e.g., bottom-left, bottom-center, bottom-right).
- Extract any tables as markdown.

Output as JSON:
{
  "company_name": "str",
  "contact": "str",
  "project": "str",
  "location": "str",
  "date": "str",
  "footer": "str",
  "logo_description": "str",
  "stamp_description": "str",
  "tables": ["markdown table1", "markdown table2"]
}
"""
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
        content, _, _ = http_post_json(f"{OLLAMA_BASE_URL}/api/chat", payload, "Document Analysis")
        obj = try_parse_json(content)
        if obj:
            elements['company_name'] = obj.get('company_name', '')
            elements['contact'] = obj.get('contact', '')
            elements['project'] = obj.get('project', '')
            elements['location'] = obj.get('location', '')
            elements['date'] = obj.get('date', '')
            elements['footer'] = obj.get('footer', '')
            logo_desc = obj.get('logo_description', '').lower()
            w, h = first_page.size
            if 'top-left' in logo_desc:
                elements['logo'] = first_page.crop((0, 0, int(w * 0.3), int(h * 0.2)))
            elif 'top-center' in logo_desc:
                elements['logo'] = first_page.crop((int(w * 0.3), 0, int(w * 0.7), int(h * 0.2)))
            elif 'top-right' in logo_desc:
                elements['logo'] = first_page.crop((int(w * 0.7), 0, w, int(h * 0.2)))
            stamp_desc = obj.get('stamp_description', '').lower()
            stamp_page = pages[-1] if len(pages) > 1 else first_page
            sw, sh = stamp_page.size
            if 'bottom-left' in stamp_desc:
                elements['stamp'] = stamp_page.crop((0, int(sh * 0.8), int(sw * 0.3), sh))
            elif 'bottom-center' in stamp_desc:
                elements['stamp'] = stamp_page.crop((int(sw * 0.3), int(sh * 0.8), int(sw * 0.7), sh))
            elif 'bottom-right' in stamp_desc:
                elements['stamp'] = stamp_page.crop((int(sw * 0.7), int(sh * 0.8), sw, sh))
            tables = []
            for md in obj.get('tables', []):
                lines = [line.strip() for line in md.split('\n') if line.strip()]
                if len(lines) > 2:
                    headers = [c.strip() for c in lines[0].split('|') if c.strip()]
                    rows = []
                    for line in lines[2:]:
                        row = [c.strip() for c in line.split('|') if c.strip()]
                        if len(row) == len(headers):
                            rows.append(row)
                    if headers and rows:
                        tables.append([headers] + rows)
            elements['tables'] = tables
    return elements

# =============================
# Database Functions
# =============================
def get_valid_categories() -> List[str]:
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASS
        )
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT category as name FROM categories")
        results = cur.fetchall()
        cur.close()
        return [row['name'] for row in results]
    except Exception as e:
        print(f"DB error fetching categories: {e}")
        return [
            "Painter", "Electrician", "Furniture", "Air Conditioning (AC)", "Plumber",
            "Landscaping", "Interior Designer", "Carpenter", "Cleaning Services", "Roofing",
            "Security Systems", "Tiling", "Masonry", "Moving Services", "Window & Door Installations",
            "Pest Control", "Glass & Mirror Services", "General Contractors",
            "HVAC (Heating, Ventilation, Air Conditioning)", "Pool Services"
        ]
    finally:
        if conn:
            conn.close()

def get_vendors_by_category(category: str) -> List[Dict[str, Any]]:
    conn = None
    try:
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASS
        )
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("""
           SELECT
    v.id as vendor_id,
    v.name AS vendor_name,
    vc.email,
    vc.phone,
    vs.score,
    vs.grade,
    vs.notes,
    c.category as category_name
FROM vendor_contacts vc
JOIN vendors v ON vc.vendor_id = v.id
JOIN categories c ON v.category_id = c.id
LEFT JOIN vendor_scorecards vs ON vs.vendor_id = v.id
WHERE LOWER(c.category) = LOWER(%s)
  AND vc.is_primary = TRUE
ORDER BY vs.generated_at DESC
LIMIT 10
        """, (category,))
        results = cur.fetchall()
        cur.close()
        return results
    except Exception as e:
        print(f"DB error fetching vendors: {e}")
        return []
    finally:
        if conn:
            conn.close()

# =============================
# Generate RFQ
# =============================
def generate_rfq(requirements_text: str) -> Dict[str, Any]:
    valid_categories = get_valid_categories()
    prompt = f"""
Generate a professional Request for Quotation (RFQ) based on requirements in key-value format.

### REQUIREMENTS:
{requirements_text}

### INSTRUCTIONS:
- Determine the main category of the procurement from the following list only: {', '.join(valid_categories)}.
- If no clear match is found, select the most relevant category or default to '{valid_categories[0]}'.
- For the RFQ, extract and structure key details into a dictionary with these keys: objective, scope_of_work, equipment_details_and_budget, installation_requirements, terms_and_conditions, evaluation_criteria, submission_information.
- Use formal business language for the values.
- For sections with lists, format as newlines starting with '- '.
- Output STRICTLY as JSON:
{{
  "category": "string",
  "rfq_data": {{
    "objective": "text",
    "scope_of_work": "text",
    "equipment_details_and_budget": "text",
    "installation_requirements": "text",
    "terms_and_conditions": "text",
    "evaluation_criteria": "text",
    "submission_information": "text"
  }}
}}
"""
    payload = {
        "model": LLAMA_MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.3,
    }
    content, raw, ok = http_post_json(GROQ_URL, payload, "RFQ Generation")
    if not ok:
        raise HTTPException(status_code=500, detail="RFQ generation failed")

    obj = try_parse_json(content)
    if not obj or "category" not in obj or "rfq_data" not in obj:
        raise HTTPException(status_code=500, detail=f"JSON parsing failed. Raw: {content[:500]}...")

    selected_category = obj["category"]
    if selected_category not in valid_categories:
        selected_category = valid_categories[0]
        print(f"Warning: AI selected invalid category '{obj['category']}'. Defaulting to '{selected_category}'.")

    vendors = get_vendors_by_category(selected_category)
    obj["category"] = selected_category
    obj["vendors"] = vendors
    return obj

# =============================
# PDF Generation – FINAL & BULLETPROOF
# =============================
def generate_rfq_pdf(rfq_result: Dict[str, Any], elements: Dict[str, Any]) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=letter,
        leftMargin=0.75*inch, rightMargin=0.75*inch,
        topMargin=0.6*inch, bottomMargin=0.6*inch
    )

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('TitleStyle', parent=styles['Title'], fontSize=18, alignment=TA_CENTER, spaceAfter=20, textColor=colors.HexColor("#1a5276"), fontName='Helvetica-Bold')
    header_label = ParagraphStyle('HeaderLabel', fontSize=10, alignment=TA_RIGHT, textColor=colors.HexColor("#2c3e50"), fontName='Helvetica-Bold')
    header_value = ParagraphStyle('HeaderValue', fontSize=10, alignment=TA_LEFT, leftIndent=5, textColor=colors.HexColor("#2c3e50"), fontName='Helvetica')
    section_title = ParagraphStyle('SectionTitle', fontSize=11, fontName='Helvetica-Bold', spaceBefore=16, spaceAfter=8, textColor=colors.HexColor("#1a5276"))
    body_text = ParagraphStyle('BodyText', fontSize=10, leading=13, alignment=TA_JUSTIFY, spaceAfter=8)
    bullet_style = ParagraphStyle('Bullet', parent=body_text, leftIndent=18, bulletIndent=8, spaceAfter=4)

    story = []

    # === Logo (Top Right) - Scale down if too big ===
    if elements['logo']:
        logo_buf = BytesIO()
        elements['logo'].save(logo_buf, format='PNG')
        logo_buf.seek(0)
        logo_img = ReportLabImage(logo_buf, width=1.8*inch, height=0.8*inch)  # Fixed height
        logo_img = KeepInFrame(maxWidth=1.8*inch, maxHeight=0.8*inch, content=[logo_img], hAlign=TA_RIGHT)
        story.append(logo_img)
        story.append(Spacer(1, 10))

    # === Title ===
    story.append(Paragraph("Request for Quotation (RFQ)", title_style))
    story.append(Spacer(1, 16))

    # === Header Info ===
    header_data = []
    if elements['company_name']:
        header_data.append([Paragraph("Client Name:", header_label), Paragraph(elements['company_name'], header_value)])
    if elements['project']:
        header_data.append([Paragraph("Project:", header_label), Paragraph(elements['project'], header_value)])
    if elements['location']:
        header_data.append([Paragraph("Location:", header_label), Paragraph(elements['location'], header_value)])
    if elements['date']:
        header_data.append([Paragraph("Date:", header_label), Paragraph(elements['date'], header_value)])

    if header_data:
        header_table = Table(header_data, colWidths=[1.6*inch, 5.3*inch])
        header_table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('GRID', (0, 0), (-1, -1), 0, colors.transparent)]))
        story.append(header_table)
        story.append(Spacer(1, 20))

    # === RFQ Sections ===
    rfq_data = rfq_result['rfq_data']
    section_keys = [
        'objective', 'scope_of_work', 'equipment_details_and_budget',
        'installation_requirements', 'terms_and_conditions',
        'evaluation_criteria', 'submission_information'
    ]
    table_added = False

    for idx, key in enumerate(section_keys):
        if key not in rfq_data: continue
        title = f"{idx+1}. {key.replace('_', ' ').title()}"
        story.append(Paragraph(title, section_title))

        value = rfq_data[key].strip()
        lines = [ln.strip() for ln in value.split('\n') if ln.strip()]

        if lines and all(ln.startswith('-') for ln in lines):
            for line in lines:
                text = line[1:].strip()
                story.append(Paragraph(f"• {text}", bullet_style))
        else:
            story.append(Paragraph(value, body_text))

        story.append(Spacer(1, 10))

        if key == 'equipment_details_and_budget' and elements['tables'] and not table_added:
            for table_data in elements['tables']:
                n = len(table_data[0])
                col_w = [5.3*inch / n] * n
                t = Table(table_data, colWidths=col_w)
                t.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1a5276")),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 9),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#f8f9fa")),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ]))
                story.append(t)
                story.append(Spacer(1, 15))
            table_added = True

    # === Vendors Table ===
    vendors = rfq_result.get('vendors', [])
    if vendors:
        vendor_data = [['Vendor Name', 'Email', 'Phone', 'Score', 'Grade', 'Notes']]
        for v in vendors:
            vendor_data.append([
                v.get('vendor_name', ''),
                v.get('email', ''),
                v.get('phone', ''),
                str(v.get('score', '')),
                v.get('grade', ''),
                v.get('notes', '')
            ])
        col_w = [1.6*inch, 1.6*inch, 1.1*inch, 0.6*inch, 0.6*inch, 1.5*inch]
        vt = Table(vendor_data, colWidths=col_w)
        vt.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1a5276")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor("#f8f9fa")),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(Paragraph("Recommended Vendors", section_title))
        story.append(Spacer(1, 8))
        story.append(vt)

    # === Stamp (Bottom Center) - Scale down ===
    if elements['stamp']:
        story.append(Spacer(1, 30))
        stamp_buf = BytesIO()
        elements['stamp'].save(stamp_buf, format='PNG')
        stamp_buf.seek(0)
        stamp_img = ReportLabImage(stamp_buf, width=1.6*inch, height=0.8*inch)
        stamp_img = KeepInFrame(maxWidth=1.6*inch, maxHeight=0.8*inch, content=[stamp_img], hAlign=TA_CENTER)
        story.append(stamp_img)

    # === Footer ===
    if elements['footer'] and 'azizi' in elements['footer'].lower():
        story.append(Spacer(1, 20))
        footer_p = Paragraph(elements['footer'], ParagraphStyle(
            'Footer', fontSize=10, alignment=TA_CENTER, textColor=colors.HexColor("#1a5276"), fontName='Helvetica-Bold'
        ))
        story.append(footer_p)

    doc.build(story)
    return buffer.getvalue()

# =============================
# Pydantic Models
# =============================
class FileUrlRequest(BaseModel):
    file_url: str

# =============================
# Helper: download file
# =============================
def download_file_from_url(url: str) -> bytes:
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file from URL: {url}. Error: {str(e)}")

# =============================
# API Endpoint – RETURNS JSON FORMAT
# =============================
@app.post("/generate-rfq-from-document")
async def generate_rfq_from_document(request: FileUrlRequest):
    try:
        file_bytes = download_file_from_url(request.file_url)
        filename = request.file_url.split("/")[-1] if "/" in request.file_url else "requirements.pdf"

        extracted_text, pages = extract_text_from_file(file_bytes, filename)
        if not extracted_text.strip():
            raise HTTPException(status_code=400, detail="Failed to extract text from file")

        elements = extract_document_elements(pages)
        rfq_result = generate_rfq(extracted_text)

        # === FIX: Convert Decimal score to string for JSON serialization ===
        vendors = []
        for vendor in rfq_result.get("vendors", []):
            v = dict(vendor)
            if 'score' in v and v['score'] is not None:
                v['score'] = str(v['score'])  # This is the ONLY fix
            vendors.append(v)

        # Prepare structured JSON
        structured_data = {
            "header": {
                "company_name": elements["company_name"],
                "project": elements["project"],
                "location": elements["location"],
                "date": elements["date"],
                "footer": elements["footer"]
            },
            "logo_base64": image_to_base64(elements["logo"]) if elements["logo"] else None,
            "stamp_base64": image_to_base64(elements["stamp"]) if elements["stamp"] else None,
            "tables": elements["tables"],
            "rfq": {
                "category": rfq_result["category"],
                "sections": rfq_result["rfq_data"]
            },
            "vendors": vendors
        }

        return JSONResponse(content=structured_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Process failed: {str(e)}")

@app.get("/")
def root():
    return {"message": "AI Procurement Assistant API is running. Visit /docs for interactive documentation."}