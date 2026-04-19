"""
Audio processing using OpenAI Whisper for Speech-to-Text.
"""
import os
from typing import Tuple, Dict
import torch
import whisper
from textblob import TextBlob
from llm_config import WHISPER_MODEL_SIZE, TEMP_AUDIO_DIR


# Global Whisper model instance
_whisper_model = None


def load_whisper_model():
    """Load Whisper model (singleton pattern)."""
    global _whisper_model
    if _whisper_model is None:
        print(f"Loading Whisper model ({WHISPER_MODEL_SIZE})...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        _whisper_model = whisper.load_model(WHISPER_MODEL_SIZE, device=device)
        print(f"Whisper model loaded successfully on {device}")
    return _whisper_model


def correct_grammar_and_typos(text: str) -> str:
    """
    Correct grammar and typos in the transcribed text.
    Uses TextBlob for spelling correction and basic text cleaning.
    
    Args:
        text: Input text to correct
        
    Returns:
        Corrected text
    """
    try:
        # Clean up extra whitespace
        text = ' '.join(text.split())
        
        # Use TextBlob for spelling correction
        blob = TextBlob(text)
        corrected_text = str(blob.correct())
        
        # Capitalize first letter of sentences
        sentences = corrected_text.split('. ')
        corrected_text = '. '.join(s.capitalize() if s else s for s in sentences)
        
        return corrected_text.strip()
    except Exception as e:
        print(f"Grammar correction error: {e}")
        # Return original text if correction fails
        return text.strip()


def detect_speech_end(result: dict, silence_threshold: float = 1.5) -> Tuple[bool, str]:
    """
    Detect if speech has ended based on silence duration and segment analysis.
    
    Args:
        result: Whisper transcription result with segments
        silence_threshold: Seconds of silence to consider as end of speech
    
    Returns:
        Tuple of (speech_ended, reason)
    """
    try:
        segments = result.get("segments", [])
        
        if not segments:
            return True, "No speech segments detected"
        
        # Get the last segment
        last_segment = segments[-1]
        audio_end = last_segment.get("end", 0)
        
        # Check if there's a long pause at the end
        total_duration = result.get("duration", audio_end)
        
        # Calculate silence at the end
        silence_duration = total_duration - audio_end
        
        if silence_duration >= silence_threshold:
            return True, f"Silence detected: {silence_duration:.2f}s at end"
        
        # Check for natural speech end indicators
        text = result.get("text", "").strip()
        
        # Check if last segment ends with sentence-ending punctuation
        if text and text[-1] in ['.', '!', '?']:
            # Check gap between last two segments
            if len(segments) >= 2:
                second_last = segments[-2]
                gap = last_segment.get("start", 0) - second_last.get("end", 0)
                if gap >= 0.8:  # 800ms pause between segments
                    return True, f"Natural pause detected: {gap:.2f}s between sentences"
        
        return False, "Speech may continue"
        
    except Exception as e:
        print(f"Speech end detection error: {e}")
        return True, f"Detection error: {str(e)}"


def transcribe_audio(file_path: str, auto_detect_end: bool = True) -> Tuple[str, Dict]:
    """
    Transcribe audio to text using OpenAI Whisper.
    Performs grammar and typo correction on the transcribed text.
    Optionally detects if speech has ended.
    
    Args:
        file_path: Path to audio file
        auto_detect_end: Whether to detect speech end automatically
    
    Returns:
        Tuple of (corrected_text, metadata)
    """
    try:
        model = load_whisper_model()
        print(f"Transcribing audio file: {file_path}")
        
        # Transcribe audio using Whisper with segment detection
        result = model.transcribe(
            file_path,
            language="en",
            task="transcribe",
            fp16=False,  # Disable FP16 for CPU compatibility
            verbose=False,
            word_timestamps=False
        )
        
        # Extract transcribed text
        transcribed_text = result.get("text", "").strip()
        
        # Initialize metadata
        metadata = {
            "duration": result.get("duration", 0),
            "segments_count": len(result.get("segments", [])),
            "speech_ended": False,
            "end_reason": "Not checked"
        }
        
        if not transcribed_text:
            metadata["speech_ended"] = True
            metadata["end_reason"] = "No speech detected"
            return "No speech detected in the audio.", metadata
        
        print(f"Transcribed text: {transcribed_text}")
        
        # Detect if speech has ended
        if auto_detect_end:
            speech_ended, reason = detect_speech_end(result)
            metadata["speech_ended"] = speech_ended
            metadata["end_reason"] = reason
            print(f"Speech end detection: {speech_ended} - {reason}")
        
        # Apply grammar and typo correction
        corrected_text = correct_grammar_and_typos(transcribed_text)
        
        print(f"Corrected text: {corrected_text}")
        
        return corrected_text, metadata
        
    except Exception as e:
        print(f"Audio transcription error: {e}")
        error_metadata = {
            "duration": 0,
            "segments_count": 0,
            "speech_ended": True,
            "end_reason": f"Error: {str(e)}"
        }
        return f"Error transcribing audio: {str(e)}", error_metadata


def cleanup_temp_audio():
    """Clean up temporary audio files."""
    try:
        if os.path.exists(TEMP_AUDIO_DIR):
            for file in os.listdir(TEMP_AUDIO_DIR):
                file_path = os.path.join(TEMP_AUDIO_DIR, file)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        print(f"Cleaned up: {file_path}")
                except Exception as e:
                    print(f"Error removing {file_path}: {e}")
    except Exception as e:
        print(f"Error during cleanup: {e}")
