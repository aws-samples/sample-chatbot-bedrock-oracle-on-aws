import sys
import os
from pathlib import Path
from typing import Dict, List
import logging
from dotenv import load_dotenv
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import base64 
import boto3
import oracledb
import streamlit as st
from PyPDF2 import PdfReader
from langchain_aws import BedrockEmbeddings, ChatBedrock
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores.oraclevs import OracleVS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain.chains import ConversationalRetrievalChain

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
MAX_CHUNK_SIZE = 2000
MAX_CONCURRENT_REQUESTS = 5
RATE_LIMIT_DELAY = 0.5

def set_custom_style():
  """Amazon-flavored theme, tightened spacing, remove ghost ovals."""
  st.markdown("""
    <style>
    /* Remove unwanted empty ovals/spacers in the sidebar */
    section[data-testid="stSidebar"] .stContainer > div:empty,
    section[data-testid="stSidebar"] .stVerticalBlock > div:empty,
    section[data-testid="stSidebar"] [data-baseweb="progressbar"] {
      display: none !important;
    }

    html, body, .stApp {
      height: 100%;
      background: #0B1020;
      color: #E5E7EB;
    }

    .stAppViewContainer .main .block-container {
      padding-top: 1rem !important;
      padding-bottom: 2rem !important;
      max-width: 1200px;
    }
    section[data-testid="stSidebar"] > div {
      padding-top: 1rem !important;
    }

    .main-header {
      color: #F9FAFB;
      font-size: 2.2rem;
      font-weight: 800;
      margin-bottom: 1.25rem;
    }

    /* Brand tiles */
    .brand-tile {
      margin: 0 0 8px 0 !important;
      padding: 10px !important;
      border: 1.5px solid #3B82F6 !important;
      border-radius: 14px !important;
      background: linear-gradient(180deg, #111827 0%, #0F1626 100%) !important;
      box-shadow: 0 6px 16px rgba(0,0,0,.28) !important;
    }
    .brand-name {
      text-align: center;
      font-weight: 600;
      color: #E5E7EB;
      margin-top: 6px;
      font-size: .95rem;
    }
    .brand-tile img { width: 100%; border-radius: 10px; display: block; }
    .plus-divider {
      font-size: 1.5rem;
      font-weight: 800;
      text-align: center;
      margin: 2px 0 6px 0 !important;
      color: #9CA3AF;
    }

    /* Metrics card (white/black as requested) */
    .metrics-container {
      background: #FFFFFF;
      color: #111827;
      padding: 0.9rem;
      border-radius: 12px;
      border: 1px solid #E5E7EB;
      margin-top: 10px;
    }
    .metrics-title {
      color: #111827 !important;
      font-weight: 700;
      margin-bottom: .5rem;
    }

    /* Chat bubbles */
    .chat-message {
      padding: 1rem;
      border-radius: 10px;
      margin-bottom: 0.75rem;
    }
    .user-message { background: #182235; color: #FFFFFF; }
    .bot-message  { background: #111827; color: #FFFFFF; }

    /* Inputs & buttons */
    .stTextInput>div>div>input {
      background: #0F172A;
      color: #F3F4F6;
      border: 1px solid #25314A;
    }
    .stButton>button {
      background-color: #FF9900 !important;  /* AWS Orange */
      color: #0B1020 !important;
      font-weight: 700 !important;
      border: 0 !important;
    }
    .stButton>button:hover {
      filter: brightness(1.05);
      transform: translateY(-1px);
      box-shadow: 0 10px 18px rgba(255,153,0,.35);
    }
    .stProgress > div > div > div {
      background: linear-gradient(90deg, #60A5FA, #FF9900);
    }
    
    /* Make file uploader text white */
    .stFileUploader label {
        color: #FFFFFF !important;
    }
    
    /* Style for the upload button */
    .stFileUploader button[data-testid="stFileUploadDropzone"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #E5E7EB !important;
        padding: 8px 16px !important;
    }
    
    /* Style for the file size limit text */
    .stFileUploader div[data-testid="stMarkdownContainer"] p {
        color: #FFFFFF !important;
    }
    
    /* Make text input label white */
    .stTextInput label {
        color: #FFFFFF !important;
    }

    /* Style for upload area text */
    [data-testid="stFileUploadDropzone"] {
        color: #000000 !important;
    }
    
    /* Style specifically for "Drag and drop" text */
    [data-testid="stFileUploadDropzone"] span:first-child {
        color: #000000 !important;
    }
    
    /* Style for file size limit text */
    [data-testid="stFileUploadDropzone"] span:last-child {
        color: #FFFFFF !important;
    }
    
    /* Style for all markdown text */
    .stMarkdown {
        color: #FFFFFF !important;
    }
    
    /* Ensure all labels are white */
    label {
        color: #FFFFFF !important;
    }
    </style>
  """, unsafe_allow_html=True)

# Sidebar image tag helper
def _img_tag(path: str, alt: str) -> str:
  if os.path.exists(path):
    with open(path, "rb") as f:
      b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = path.split(".")[-1].lower()
    mime = "image/svg+xml" if ext == "svg" else ("image/jpeg" if ext in ("jpg","jpeg") else "image/png")
    return f'<img alt="{alt}" src="data:{mime};base64,{b64}" />'
  return f'<div class="brand-name">{alt}</div>'

def extract_text_from_pdf(pdf_file) -> str:
  """Extract text content from a PDF file."""
  try:
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
      text += page.extract_text()
    return text
  except Exception as e:
    logger.info(f"Error extracting text from PDF: {e}")
    raise

def chunk_text(text: str) -> List[str]:
  """Split text into smaller chunks to avoid throttling."""
  try:
    splitter = RecursiveCharacterTextSplitter(
      separators=["\n\n", "\n", ".", " "],
      chunk_size=MAX_CHUNK_SIZE,
      chunk_overlap=100,
      length_function=len
    )
    return splitter.split_text(text)
  except Exception as e:
    logger.info(f"Error chunking text: {e}")
    raise

def create_documents(chunks: List[str]) -> List[Document]:
  """Create document objects with metadata from text chunks."""
  return [
    Document(
      page_content=text,
      metadata={'id': str(i), 'link': f'Page {i}'}
    )
    for i, text in enumerate(chunks)
  ]

def process_chunk_with_delay(chunk: Document, embedder) -> np.ndarray:
  """Process a single chunk with rate limiting."""
  #time.sleep(RATE_LIMIT_DELAY)
  return embedder.embed_documents([chunk.page_content])[0]

def batch_process_embeddings(docs: List[Document], embedder) -> List[np.ndarray]:
  """Process embeddings in batches with rate limiting."""
  with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as executor:
    embeddings = list(executor.map(
      lambda doc: process_chunk_with_delay(doc, embedder),
      docs
    ))
  return embeddings

def get_oracle_connection():
  """Create and return Oracle connection."""
  try:
    if not hasattr(st.session_state, 'oracle_connection') or st.session_state.oracle_connection is None:
      connection = oracledb.connect(
        user=os.getenv('ORACLE_USER'),
        password=os.getenv('ORACLE_PASSWORD'),
        dsn=f"{os.getenv('ORACLE_HOST')}:{os.getenv('ORACLE_PORT', '1521')}/{os.getenv('ORACLE_SERVICE')}"
      )
      st.session_state.oracle_connection = connection
      logger.info("New Oracle connection established successfully")
    return st.session_state.oracle_connection
  except Exception as e:
    logger.info(f"Error creating Oracle connection: {e}")
    raise

def check_connection():
  """Check if the Oracle connection is healthy and reinitialize if needed."""
  try:
    connection = st.session_state.get('oracle_connection')
    if connection is None:
      st.session_state.oracle_connection = get_oracle_connection()
      return

    try:
      with connection.cursor() as cursor:
        cursor.execute("SELECT 1 FROM DUAL")
    except Exception as e:
      logger.warning(f"Connection test failed: {e}")
      try:
        connection.close()
      except Exception:
        pass
      st.session_state.oracle_connection = get_oracle_connection()
  except Exception as e:
    logger.info(f"Error checking connection: {e}")
    raise

def safe_close_connection():
  """Safely close the Oracle connection."""
  if hasattr(st.session_state, 'oracle_connection') and st.session_state.oracle_connection is not None:
    try:
      if st.session_state.oracle_connection.ping():
        st.session_state.oracle_connection.close()
        logger.info("Oracle connection closed successfully")
    except Exception as e:
      logger.warning(f"Error during connection cleanup: {e}")
    finally:
      st.session_state.oracle_connection = None

def initialize_bedrock_embeddings():
  """Initialize and return Bedrock embeddings."""
  try:
    client = boto3.client("bedrock-runtime", 'us-east-1')
    return BedrockEmbeddings(
      model_id="amazon.titan-embed-text-v2:0",
      client=client
    )
  except Exception as e:
    logger.info(f"Error initializing Bedrock embeddings: {e}")
  raise

def create_conversation_chain(vectorstore):
  """Create a conversation chain for Q&A."""
  try:
    llm = ChatBedrock(
      model_id="us.anthropic.claude-3-sonnet-20240229-v1:0",
      client=boto3.client("bedrock-runtime", 'us-east-1')
    )
    return ConversationalRetrievalChain.from_llm(
      llm=llm,
      retriever=vectorstore.as_retriever(),
      return_source_documents=True
    )
  except Exception as e:
    logger.info(f"Error creating conversation chain: {e}")
    raise

def init_session_state():
  """Initialize session state variables."""
  session_vars = {
    'oracle_connection': None,
    'vectorstore': None,
    'conversation': None,
    'chat_history': [],
    'processed_files': set(),
    'total_chunks_processed': 0
  }

  for var, value in session_vars.items():
    if var not in st.session_state:
      st.session_state[var] = value

  if st.session_state.oracle_connection is None:
    try:
      st.session_state.oracle_connection = get_oracle_connection()
    except Exception as e:
      logger.warning(f"Could not initialize Oracle connection: {e}")


def display_sidebar():
  """Amazon Bedrock + Oracle Database@AWS tiles and System Metrics (white/black)."""
  with st.sidebar:
    bedrock_html = _img_tag("amazon-bedrock.png", "Amazon Bedrock")
    oracle_html  = _img_tag("oracle-database-aws.png", "Oracle Database@AWS")

    st.markdown(f"""
      <div style="display:flex; flex-direction:column; gap:8px;">
        <div class="brand-tile">{bedrock_html}</div>
        <div class="plus-divider">+</div>
        <div class="brand-tile">{oracle_html}</div>
      </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="metrics-container"><div class="metrics-title">System Metrics</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
      st.metric("Processed Files", len(st.session_state.processed_files))
    with col2:
      st.metric("Questions Answered", len(st.session_state.chat_history))
    st.markdown('</div>', unsafe_allow_html=True)

def show_processing_progress(total_chunks: int):
  """Display progress bar for document processing."""
  progress_bar = st.progress(0)
  progress_text = st.empty()

  for i in range(total_chunks):
    progress = (i + 1) / total_chunks
    progress_bar.progress(progress)
    progress_text.text(f"Processing chunk {i + 1}/{total_chunks}")
    #time.sleep(0.1)

  progress_bar.empty()
  progress_text.empty()

def display_chat_history():
  """Display chat history with improved formatting (unchanged logic)."""
  for i, (question, answer) in enumerate(st.session_state.chat_history):
    st.markdown(f'<div class="chat-message user-message"><b>You:</b> {question}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chat-message bot-message"><b>Assistant:</b> {answer}</div>', unsafe_allow_html=True)

def main():
  """Main application function."""
  set_custom_style()
  init_session_state()
  display_sidebar()

  # Updated UI title
  st.markdown('<h1 class="main-header">🤖 Chatbot Powered by Amazon Bedrock using Oracle 26ai</h1>', unsafe_allow_html=True)

  # Document Upload Section
  st.markdown("### Document Upload")
  uploaded_files = st.file_uploader(
    "Choose PDF files",
    type="pdf",
    accept_multiple_files=True
  )

  if uploaded_files:
    total_size = sum(file.size for file in uploaded_files)
    st.info(f"Total upload size: {total_size/1024/1024:.2f} MB")

    if st.button("Process Documents", type="primary"):
      try:
        for pdf_file in uploaded_files:
          if pdf_file.name not in st.session_state.processed_files:
            with st.spinner(f"Processing {pdf_file.name}..."):
              text = extract_text_from_pdf(pdf_file)
              chunks = chunk_text(text)
              docs = create_documents(chunks)

              show_processing_progress(len(docs))

              embedder = initialize_bedrock_embeddings()
              embeddings = batch_process_embeddings(docs, embedder)

              vectorstore = OracleVS.from_documents(
                docs,
                embedder,
                client=st.session_state.oracle_connection,
                table_name="ORAVSEMBEDDING",
                distance_strategy=DistanceStrategy.DOT_PRODUCT
              )

              st.session_state.vectorstore = vectorstore
              st.session_state.processed_files.add(pdf_file.name)
              st.session_state.total_chunks_processed += len(docs)

        st.success("All documents processed successfully!")
      except Exception as e:
        st.error(f"Error during processing: {e}")

  # Questions Section
  st.markdown("### Ask Questions")
  question = st.text_input("Enter your question:")

  if question:
    if st.button("Ask", type="primary"):
      try:
        if not st.session_state.vectorstore:
          st.warning("Please process documents first!")
        else:
          check_connection()

          if st.session_state.conversation is None:
            st.session_state.conversation = create_conversation_chain(
              st.session_state.vectorstore
            )

          with st.spinner("Thinking..."):
            response = st.session_state.conversation.invoke({
              "question": question,
              "chat_history": st.session_state.chat_history
            })

            st.session_state.chat_history.append((question, response['answer']))
            display_chat_history()
      except Exception as e:
        st.error(f"Error processing question: {e}")

  if st.session_state.chat_history:
    if st.button("Clear Chat History"):
      st.session_state.chat_history = []
      st.rerun()

if __name__ == '__main__':
  st.set_page_config(
    page_title="Chatbot Powered by Amazon Bedrock using Oracle 26ai",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
  )

  BEDROCK_CLIENT = boto3.client(
    "bedrock-runtime",
    region_name=os.getenv('AWS_DEFAULT_REGION', 'us-east-1')
  )

  try:
    main()
  except Exception as e:
    logger.error(f"Application error: {e}")
    st.error(f"An unexpected error occurred: {e}")
  finally:
    safe_close_connection()


