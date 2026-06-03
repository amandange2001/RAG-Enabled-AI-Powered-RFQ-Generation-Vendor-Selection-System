# streamlit_email_monitor.py
import os
import re
import email
import imaplib
import logging
from datetime import datetime
from email.header import decode_header
import streamlit as st
import pandas as pd

# Ensure directories exist
DOWNLOAD_BASE_DIR = "downloads"
LOG_DIR = "logs"
os.makedirs(DOWNLOAD_BASE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Logging setup
log_file = os.path.join(LOG_DIR, f"streamlit_email_{datetime.now().strftime('%Y%m%d')}.log")
file_handler = logging.FileHandler(log_file, encoding='utf-8')
file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
console_handler = logging.StreamHandler()
console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.handlers.clear()  # Prevent duplicate logs in Streamlit
logger.addHandler(file_handler)
logger.addHandler(console_handler)

def decode_mime_words(s):
    """Safely decode MIME-encoded email headers"""
    if not s:
        return ""
    try:
        decoded_fragments = decode_header(s)
        fragments = []
        for fragment, encoding in decoded_fragments:
            if isinstance(fragment, bytes):
                fragment = fragment.decode(encoding or 'utf-8', errors='replace')
            fragments.append(fragment)
        return ''.join(fragments)
    except Exception as e:
        logger.warning(f"Header decoding failed: {e}")
        return s

def clean_filename(name):
    """Remove invalid characters for Windows/Linux filenames"""
    if not name:
        return "unnamed"
    # Remove or replace invalid characters
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name)
    # Remove leading/trailing spaces and dots
    name = name.strip('. ')
    return name[:100] or "unnamed"

def extract_sender_email(sender):
    """Extract raw email address from 'Name <email@domain.com>'"""
    if not sender:
        return "unknown@example.com"
    # Find email within <>
    match = re.search(r'<([^>]+)>', sender)
    if match:
        return match.group(1).strip()
    # Fallback: assume entire string is email
    return sender.strip()

def extract_vendor_name(sender):
    """Extract clean vendor name from sender string"""
    if not sender:
        return "vendor"
    name_part = sender.split('<')[0].strip()
    if '@' in name_part:
        name_part = name_part.split('@')[0]
    return clean_filename(name_part)

def get_keyword_match(text, keyword_phrase):
    """Check if ANY significant word in keyword_phrase appears in text"""
    if not text or not keyword_phrase:
        return False
    text_lower = text.lower()
    words = re.findall(r'\w+', keyword_phrase.lower())
    stop_words = {'and', 'or', 'the', 'for', 'to', 'of', 'in', 'on', 'at', 'by', 'with', 'a', 'an'}
    significant_words = [w for w in words if w not in stop_words and len(w) > 2]
    return any(word in text_lower for word in significant_words)

# Global stop flag
if "stop_monitoring" not in st.session_state:
    st.session_state.stop_monitoring = False

def download_attachments_by_keyword(email_address, email_password, imap_server, keyword, max_emails):
    """Download PDF attachments from unread emails matching keyword in subject"""
    try:
        mail = imaplib.IMAP4_SSL(imap_server, timeout=30)
        mail.login(email_address, email_password)
        mail.select("inbox")
        logger.info(f"Connected to inbox. Searching for keyword: '{keyword}'")

        status, messages = mail.search(None, 'UNSEEN')
        if status != "OK":
            st.error("❌ Failed to search unread emails")
            return []

        email_ids = messages[0].split()
        # Take most recent N emails (IMAP returns oldest first)
        email_ids = email_ids[-max_emails:] if email_ids else []
        logger.info(f"Checking up to {len(email_ids)} unread emails (limit: {max_emails})")

        downloaded_files = []
        email_senders = []  # Store sender emails for UI

        for e_id in email_ids:
            if st.session_state.stop_monitoring:
                logger.info("Monitoring stopped by user.")
                break

            try:
                status, msg_data = mail.fetch(e_id, "(RFC822)")
                if status != "OK":
                    continue

                raw_email = msg_data[0][1]
                msg = email.message_from_bytes(raw_email)

                subject = decode_mime_words(msg.get("Subject", ""))
                sender_raw = msg.get("From", "")
                sender_decoded = decode_mime_words(sender_raw)
                sender_email = extract_sender_email(sender_raw)

                logger.info(f"Checking: '{subject}' from {sender_email}")

                # Match keyword in SUBJECT only
                if not get_keyword_match(subject, keyword):
                    logger.info("No keyword match in subject. Skipping.")
                    continue

                # Check for PDF attachments
                has_pdf = False
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_disposition() == "attachment":
                            filename = part.get_filename()
                            if filename and filename.lower().endswith(".pdf"):
                                has_pdf = True
                                break
                else:
                    filename = msg.get_filename()
                    if filename and filename.lower().endswith(".pdf"):
                        has_pdf = True

                if not has_pdf:
                    logger.info("No PDF attachment found. Skipping.")
                    continue

                # Save file
                keyword_clean = clean_filename(keyword.lower().replace(" ", "_"))
                keyword_dir = os.path.join(DOWNLOAD_BASE_DIR, keyword_clean)
                os.makedirs(keyword_dir, exist_ok=True)

                vendor_name = extract_vendor_name(sender_decoded)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                new_filename = f"{keyword_clean}_{vendor_name}_{timestamp}.pdf"
                filepath = os.path.join(keyword_dir, new_filename)

                # Extract and save PDF
                pdf_payload = None
                if msg.is_multipart():
                    for part in msg.walk():
                        if (part.get_content_disposition() == "attachment" and 
                            part.get_filename() and 
                            part.get_filename().lower().endswith(".pdf")):
                            pdf_payload = part.get_payload(decode=True)
                            break
                else:
                    if msg.get_filename() and msg.get_filename().lower().endswith(".pdf"):
                        pdf_payload = msg.get_payload(decode=True)

                if pdf_payload:
                    with open(filepath, "wb") as f:
                        f.write(pdf_payload)
                    downloaded_files.append(filepath)
                    email_senders.append(sender_email)
                    logger.info(f"✅ Downloaded: {filepath} from {sender_email}")

                # Mark as read
                mail.store(e_id, '+FLAGS', '\\Seen')

            except Exception as e:
                logger.error(f"Error processing email {e_id}: {str(e)}")
                continue

        mail.close()
        mail.logout()
        return downloaded_files, email_senders

    except Exception as e:
        logger.error(f"Critical error: {str(e)}")
        st.error(f"📧 Email connection failed: {str(e)}")
        return [], []

# =============================
# Streamlit UI
# =============================
st.set_page_config(page_title="📧 Smart Quotation Downloader", layout="wide")
st.title("📧 Smart Quotation Downloader")
st.markdown("""
Automatically download **PDF quotations** from unread emails where the **subject** contains your keyword.  
Files are saved in category folders, and **sender email addresses are displayed**.
""")

# Email credentials
st.subheader("🔐 Email Credentials")
col1, col2 = st.columns(2)
with col1:
    email_address = st.text_input("📧 Email Address", placeholder="quotations@company.com")
with col2:
    email_password = st.text_input("🔑 App Password", type="password", placeholder="Gmail App Password")

imap_server = st.text_input(
    "🌐 IMAP Server", 
    value="imap.gmail.com",
    help="Gmail: imap.gmail.com | Outlook: outlook.office365.com | Yahoo: imap.mail.yahoo.com"
)

# Keyword and limit
col3, col4 = st.columns(2)
with col3:
    keyword = st.text_input("🔍 Keyword(s)", placeholder="e.g., electronics, server hardware")
with col4:
    max_emails = st.number_input("📥 Max Emails to Check", min_value=1, max_value=500, value=50, step=10)

# Action buttons
btn_col1, btn_col2 = st.columns([1, 1])
with btn_col1:
    start_btn = st.button("🚀 Start Download", type="primary")
with btn_col2:
    stop_btn = st.button("⏹️ Stop")

if stop_btn:
    st.session_state.stop_monitoring = True
    st.info("⏹️ Monitoring will stop after current email.")

if start_btn:
    st.session_state.stop_monitoring = False
    if not email_address or not email_password:
        st.error("⚠️ Please enter email and password.")
    elif not keyword.strip():
        st.error("⚠️ Please enter a keyword.")
    else:
        keyword = keyword.strip()
        with st.spinner(f"🔍 Checking up to {max_emails} emails for: **{keyword}**"):
            downloaded_files, sender_emails = download_attachments_by_keyword(
                email_address, email_password, imap_server, keyword, max_emails
            )

        if downloaded_files:
            st.success(f"✅ Downloaded {len(downloaded_files)} quotation(s)!")
            st.subheader("📥 Downloaded Quotations")
            
            # Display in a table
            data = []
            for f, sender in zip(downloaded_files, sender_emails):
                data.append({
                    "File": os.path.basename(f),
                    "From Email": sender,
                    "Category": os.path.basename(os.path.dirname(f))
                })
            
            df = pd.DataFrame(data)
            st.dataframe(df, use_container_width=True)
            
            st.info(f"📁 All files saved in: `{DOWNLOAD_BASE_DIR}/{clean_filename(keyword.lower().replace(' ', '_'))}/`")
        else:
            st.info("📭 No matching unread emails with PDF attachments found.")

# Show logs
with st.expander("📜 Debug Logs"):
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                logs = f.read()
        except UnicodeDecodeError:
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                logs = f.read()
        st.text_area("Recent Logs", logs[-3000:], height=250)
    else:
        st.info("No logs yet.")

st.markdown("---")
st.caption("✅ Production-ready • 📩 Shows sender email • 🛡️ Secure • 📁 Auto-categorized")