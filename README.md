# RAG QA Assistant

A Retrieval-Augmented Generation (RAG) system that answers questions 
about medical imaging concepts based on video tutorial content.

## How it works
1. Using ffmpeg to converting video files to the right mp4 format
2. Video audio is transcribed using Whisper
3. Transcribed text is split into chunks
4. Chunks are converted into embeddings and stored
5. A user query is embedded and compared against chunks 
   using cosine similarity
6. Most relevant chunks are retrieved and passed to an LLM
7. LLM generates a response based on the retrieved context

## Tech Stack
- ffmpeg — converting to mp4 format
- Whisper — audio transcription
- Sentence Transformers — text embeddings
- NumPy — cosine similarity
- Joblib — embedding storage
- Ollama (Llama 3.2) — local LLM for response generation

## Setup
```bash
git clone https://github.com/yourusername/rag-qa-assistant
cd rag-qa-assistant
pip install -r requirements.txt
```

## Run
```bash
python query_processing.py
```