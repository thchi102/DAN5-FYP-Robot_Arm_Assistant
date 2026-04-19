"""
Main FastAPI application for the LLM-powered robot assistant.
Refactored version with modular architecture.
"""
import logging
import os
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Suppress debug messages from HTTP and search libraries
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
# DuckDuckGo search libraries
logging.getLogger("primp").setLevel(logging.WARNING)
logging.getLogger("primp.utils").setLevel(logging.WARNING)
logging.getLogger("rquest").setLevel(logging.WARNING)
logging.getLogger("rquest.connect").setLevel(logging.WARNING)
logging.getLogger("rquest.util").setLevel(logging.WARNING)
logging.getLogger("hpack").setLevel(logging.WARNING)
logging.getLogger("hpack.hpack").setLevel(logging.WARNING)
logging.getLogger("hpack.table").setLevel(logging.WARNING)
logging.getLogger("ddgs").setLevel(logging.WARNING)
logging.getLogger("ddgs.ddgs").setLevel(logging.WARNING)
logging.getLogger("cookie_store").setLevel(logging.WARNING)

# Import our modules
from llm_config import (
    SERVER_HOST,
    SERVER_PORT,
    TEMP_AUDIO_DIR
)
from audio_processing import load_whisper_model

# Import centralized state
from state import init_kokoro_tts

# Import routers
from routers import chat, voice, memory, tts, status

# Initialize the app
app = FastAPI(title="VLA Robot Assistant", version="2.0")

# Allow CORS for mobile device access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    print("=" * 60)
    print("Starting VLA Robot Assistant Server...")
    print("=" * 60)
    
    # Pre-load Whisper model
    load_whisper_model()
    
    # Initialize Kokoro TTS
    init_kokoro_tts()
    
    # Create temp audio directory
    os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
    
    print("Prompt Classifier loaded ✓")
    print(f"Server ready at http://{SERVER_HOST}:{SERVER_PORT}")
    print("=" * 60)

# Include routers
app.include_router(status.router)
app.include_router(chat.router)
app.include_router(voice.router)
app.include_router(memory.router)
app.include_router(tts.router)

# --- Main Entry Point ---
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("VLA Robot Assistant - Refactored Architecture (Modular)")
    print("=" * 60)
    print(f"Server will run on: http://{SERVER_HOST}:{SERVER_PORT}")
    print("To connect from other devices, use your computer's IP address")
    print(f"Example: http://192.168.1.X:{SERVER_PORT}")
    print("=" * 60 + "\n")
    
    uvicorn.run("llm_app_main:app", host=SERVER_HOST, port=SERVER_PORT, reload=False)
