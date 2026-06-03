# AI Procurement Assistant System

An end-to-end AI-powered Procurement Management System that automates:

* Requirement document analysis
* RFQ (Request for Quotation) generation
* Vendor recommendation
* Email quotation collection
* OCR-based document extraction
* Quotation comparison and evaluation
* RAG-based quotation analysis using ChromaDB
* Procurement decision support

---

# Overview

This project consists of three major modules:

## 1. RFQ Generation Service

Automatically generates a professional RFQ document from requirement PDFs, scanned documents, or images.

### Features

* OCR extraction using Qwen2.5-VL
* PDF and image support
* Automatic extraction of:

  * Company Name
  * Project Name
  * Location
  * Date
  * Contact Information
  * Tables
  * Logos
  * Stamps
* AI-generated RFQ sections
* Vendor recommendation from PostgreSQL database
* Structured JSON response
* Professional PDF generation

---

## 2. Smart Email Quotation Downloader

A Streamlit application that automatically downloads vendor quotations from email.

### Features

* Gmail / Outlook / Yahoo support
* IMAP integration
* Keyword-based email filtering
* Automatic PDF attachment detection
* Vendor email extraction
* Auto-categorized storage
* Download tracking dashboard
* Activity logging

---

## 3. AI Vendor Quotation Analysis Engine

Compares vendor quotations against procurement requirements and recommends the best vendor.

### Features

* OCR extraction using Qwen2.5-VL
* RAG implementation using ChromaDB
* Semantic retrieval using embeddings
* Vendor scoring
* Exception detection
* Cost comparison
* Warranty analysis
* Delivery analysis
* Payment term evaluation
* Best vendor recommendation
* Product specification extraction
* Internet price search links generation

---

# System Architecture

```text
Requirements Document
        │
        ▼
Qwen2.5-VL OCR
        │
        ▼
Requirement Extraction
        │
        ▼
RFQ Generator (Llama 3.3)
        │
        ▼
Vendor Selection
        │
        ▼
Email Distribution
        │
        ▼
Vendor Quotations
        │
        ▼
Email Downloader
        │
        ▼
Quotation OCR
        │
        ▼
ChromaDB RAG
        │
        ▼
Quotation Analysis
        │
        ▼
Vendor Recommendation
```

---

# Technology Stack

## Backend

* FastAPI
* Python 3.10+
* PostgreSQL
* ChromaDB

## AI Models

### OCR Model

* Qwen2.5-VL

### LLM

* Llama 3.3 70B
* Groq API

### Embeddings

* GTE-Large
* Sentence Transformers

---

# Project Structure

```text
project/
│
├── rfq_service.py
├── quotation_analysis.py
├── streamlit_email_monitor.py
│
├── downloads/
├── logs/
├── chroma_db/
│
├── requirements.txt
├── README.md
└── .env
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/ai-procurement-assistant.git

cd ai-procurement-assistant
```

---

## Create Virtual Environment

```bash
python -m venv venv

source venv/bin/activate
```

Windows

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Environment Variables

Create a `.env` file:

```env
OLLAMA_HOST=localhost
OLLAMA_PORT=11434

QWEN_MODEL_NAME=qwen2.5vl:latest

LLAMA_MODEL_NAME=llama-3.3-70b-versatile

GROQ_API_KEY=your_groq_api_key

DB_HOST=localhost
DB_PORT=5432
DB_NAME=Vendor_Management_System
DB_USER=postgres
DB_PASS=password
```

---

# Run Ollama

Pull Qwen-VL model:

```bash
ollama pull qwen2.5vl:latest
```

Start Ollama:

```bash
ollama serve
```

---

# RFQ Generation API

Start server:

```bash
uvicorn rfq_service:app --reload
```

### Endpoint

```http
POST /generate-rfq-from-document
```

### Request

```json
{
  "file_url": "https://example.com/requirements.pdf"
}
```

### Response

```json
{
  "header": {},
  "rfq": {},
  "vendors": []
}
```

---

# Quotation Analysis API

Start server:

```bash
uvicorn quotation_analysis:app --reload
```

### Endpoint

```http
POST /analyze
```

### Request

```json
{
  "requirements_url": "https://example.com/rfq.pdf",
  "quotation_urls": [
    "https://example.com/vendor1.pdf",
    "https://example.com/vendor2.pdf"
  ]
}
```

### Response

```json
{
  "recommendation": {},
  "full_analysis": {},
  "detailed_vendor_tables": {},
  "summary_of_costs_and_terms": []
}
```

---

# Streamlit Email Downloader

Run:

```bash
streamlit run streamlit_email_monitor.py
```

### Workflow

1. Enter email credentials
2. Enter IMAP server
3. Enter quotation keyword
4. Start monitoring
5. PDFs automatically downloaded
6. Vendor emails extracted
7. Quotations stored by category

---

# Vendor Scoring Criteria

Each quotation is evaluated on:

| Criteria              | Score |
| --------------------- | ----- |
| Price Competitiveness | 10    |
| Specification Match   | 10    |
| Delivery Timeline     | 10    |
| Warranty & Service    | 10    |
| Payment Terms         | 10    |
| Overall Value         | 10    |

Maximum Score:

```text
60 Points
```

---

# Exception Detection

The system automatically flags:

### High Price

Quotation price exceeds average by 20%+

### Missing Information

* Warranty missing
* Delivery date missing
* Payment terms missing

### Specification Mismatch

Product specifications differ from requirements.

### Unfavorable Payment Terms

Examples:

```text
100% Advance Payment
```

### Delayed Delivery

Delivery exceeds requirement by 30%+

---

# ChromaDB RAG Workflow

```text
Vendor Quotations
        │
        ▼
OCR Extraction
        │
        ▼
Text Chunking
        │
        ▼
Embedding Generation
        │
        ▼
ChromaDB Storage
        │
        ▼
Semantic Retrieval
        │
        ▼
LLM Analysis
```

---

# Security Notes

* Never commit `.env` files.
* Use Gmail App Passwords instead of account passwords.
* Restrict API access in production.
* Use HTTPS in deployment.
* Rotate API keys periodically.

---

# Future Enhancements

* Multi-language quotation analysis
* Vendor performance prediction
* Procurement chatbot
* SAP integration
* ERP integration
* Invoice processing
* Contract intelligence
* Procurement analytics dashboard
* Vendor risk scoring
* Automated negotiation assistant

---

# Use Cases

* Construction Procurement
* Facility Management
* Manufacturing Procurement
* Government Tender Evaluation
* Vendor Management
* Procurement Audits
* Contract Management

---

# Author

**Aman Dange**

Software Engineer | AI & Procurement Automation

GitHub: https://github.com/amandange2001

LinkedIn: https://www.linkedin.com/in/aman-dange2001

---

# License

MIT License

Copyright (c) 2025 Aman Dange

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files to deal in the Software without restriction.
