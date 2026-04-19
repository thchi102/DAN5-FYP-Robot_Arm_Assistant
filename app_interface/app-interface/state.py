import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple

from pydantic import BaseModel

from llm_client import LLMClient, PromptClassifier
from memory import ConversationMemory
from robot_movements import wave_hello, happy_dance, sad_droop, reset_position, no_movement

# Thread pool for robot movements (blocking I/O)
robot_executor = ThreadPoolExecutor(max_workers=2)

# Kokoro TTS setup
kokoro_pipeline = None
kokoro_voices = {}

def init_kokoro_tts():
    """Initialize Kokoro TTS pipeline."""
    global kokoro_pipeline, kokoro_voices
    try:
        from kokoro import KPipeline
        import soundfile as sf
        
        # Initialize the pipeline (American English)
        kokoro_pipeline = KPipeline(lang_code='a')
        
        # Available voices
        kokoro_voices = {
            'af_sky': 'af_sky',      # American Female - Sky (default)
            'af_bella': 'af_bella',  # American Female - Bella
            'af_nicole': 'af_nicole', # American Female - Nicole
            'af_sarah': 'af_sarah',  # American Female - Sarah
            'am_adam': 'am_adam',    # American Male - Adam
            'am_michael': 'am_michael', # American Male - Michael
            'bf_emma': 'bf_emma',    # British Female - Emma
            'bf_isabella': 'bf_isabella', # British Female - Isabella
            'bm_george': 'bm_george', # British Male - George
            'bm_lewis': 'bm_lewis',  # British Male - Lewis
        }
        
        print("Kokoro TTS initialized ✓")
        return True
    except ImportError as e:
        print(f"Kokoro TTS not available: {e}")
        return False
    except Exception as e:
        print(f"Failed to initialize Kokoro TTS: {e}")
        return False

class TTSRequest(BaseModel):
    """Request payload for TTS endpoint."""
    text: str
    voice: str = "af_sky"

# Map movement keywords to functions
MOVEMENT_FUNCTIONS = {
    "wave_hello": wave_hello,
    "happy_dance": happy_dance,
    "sad_droop": sad_droop,
    "reset": reset_position,
    "none": no_movement,
}

def parse_llm_response(response_text: str) -> Tuple[str, str]:
    """
    Parse LLM response to extract text response and movement keyword.
    Expects JSON format: {"response": "...", "movement": "..."}
    
    Returns:
        Tuple of (response_text, movement_keyword)
    """
    try:
        # Try to find JSON in the response
        json_match = re.search(r'\{[^{}]*"response"[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            return (
                data.get("response", response_text),
                data.get("movement", "none")
            )
    except (json.JSONDecodeError, AttributeError):
        pass
    
    # Fallback: strip any tool-call JSON so it doesn't appear in the UI
    cleaned = re.sub(r'```json\s*\{.*?\}\s*```', '', response_text, flags=re.DOTALL)
    cleaned = re.sub(r'\{\s*"tool"\s*:.*?\}(?:\s*\})*', '', cleaned, flags=re.DOTALL)
    return cleaned.strip(), "none"

async def execute_robot_movement(movement_keyword: str) -> bool:
    """
    Execute robot movement asynchronously in a thread pool.
    This allows the movement to run in parallel with other async operations.
    """
    movement_func = MOVEMENT_FUNCTIONS.get(movement_keyword.lower(), no_movement)
    
    if movement_func:
        print(f"[PARALLEL] Starting robot movement: {movement_keyword}")
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(robot_executor, movement_func)
        print(f"[PARALLEL] Robot movement completed: {movement_keyword}")
        return result
    return False

# Initialize components
llm_client = LLMClient()
prompt_classifier = PromptClassifier()
conversation_memory = ConversationMemory(window_size=10)
