import os
import asyncio
import datetime
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form

from llm_config import TEMP_AUDIO_DIR
from audio_processing import transcribe_audio
from state import (
    llm_client, 
    prompt_classifier, 
    conversation_memory, 
    parse_llm_response, 
    execute_robot_movement
)

router = APIRouter()

@router.post("/voice")
async def voice_endpoint(file: UploadFile = File(...), username: Optional[str] = Form(None)):
    """
    Process voice input: transcribe, correct grammar, and respond with LLM.
    
    Args:
        file: Audio file upload
        
    Returns:
        Transcription, LLM response, and metadata
    """
    # Generate unique filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    file_extension = os.path.splitext(file.filename)[1] or ".webm"
    file_location = f"{TEMP_AUDIO_DIR}/audio_{timestamp}{file_extension}"
    
    try:
        # Save uploaded file
        with open(file_location, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        print(f"Audio file saved: {file_location}")
        
        # Transcribe audio (STT) with automatic speech end detection
        transcribed_text, metadata = transcribe_audio(file_location, auto_detect_end=True)
        
        # Check if transcription was successful
        if transcribed_text.startswith("Error") or transcribed_text.startswith("No speech"):
            return {
                "transcription": transcribed_text,
                "response": transcribed_text,
                "speech_ended": metadata.get("speech_ended", True),
                "end_reason": metadata.get("end_reason", "Unknown"),
                "duration": metadata.get("duration", 0),
                "tool_calls": []
            }
        
        print(f"Speech ended: {metadata['speech_ended']}, Reason: {metadata['end_reason']}")
        
        # Get conversation history
        history = conversation_memory.get_messages()
        
        # Step 1: Classify the transcribed prompt
        classification = prompt_classifier.classify(transcribed_text, history=history)
        print(f"Voice intent classification: {classification}")
        
        # Step 2: Get LLM response (runs in thread to not block)
        if classification["requires_robot_action"]:
            print(">>> ROBOT ACTION DETECTED (voice) - routing to robot handler")
        else:
            print(f">>> {classification['category'].upper()} (voice) - standard processing")
        
        result = await asyncio.to_thread(
            llm_client.invoke_with_tools,
            message=transcribed_text,
            conversation_history=history,
            username=username
        )
        
        # Step 3: Parse response to extract text and movement
        raw_response = result["response"]
        clean_response, movement = parse_llm_response(raw_response)
        print(f"Parsed response: {clean_response[:100]}...")
        print(f"Movement to execute: {movement}")
        
        # Step 4: Execute robot movement in parallel (fire and forget)
        robot_task = asyncio.create_task(execute_robot_movement(movement))
        
        # Save to memory (use clean response)
        conversation_memory.add_exchange(transcribed_text, clean_response)
        
        return {
            "transcription": transcribed_text,
            "response": clean_response,
            "movement": movement,
            "speech_ended": metadata.get("speech_ended", True),
            "end_reason": metadata.get("end_reason", "Unknown"),
            "duration": metadata.get("duration", 0),
            "segments": metadata.get("segments_count", 0),
            "tool_calls": result.get("tool_calls", []),
            "images": result.get("images", []),
            "iterations": result.get("iterations", 0),
            "classification": {
                "category": classification["category"],
                "confidence": classification["confidence"],
                "requires_robot_action": classification["requires_robot_action"],
                "reason": classification["reason"]
            }
        }
    
    except Exception as e:
        print(f"Voice endpoint error: {e}")
        return {
            "transcription": f"Error: {str(e)}",
            "response": f"Failed to process voice input: {str(e)}",
            "tool_calls": []
        }
    
    finally:
        # Clean up temporary file
        try:
            if os.path.exists(file_location):
                os.remove(file_location)
                print(f"Cleaned up temp file: {file_location}")
        except Exception as e:
            print(f"Error cleaning up temp file: {e}")
