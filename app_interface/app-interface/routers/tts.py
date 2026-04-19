from fastapi import APIRouter
from fastapi.responses import Response
import state

router = APIRouter()

@router.post("/tts")
async def tts_endpoint(request: state.TTSRequest):
    """
    Generate speech audio from text using local Kokoro TTS.
    
    Args:
        request: TTSRequest with text and voice selection
        
    Returns:
        WAV audio file
    """
    import io
    import soundfile as sf
    import numpy as np
    
    if state.kokoro_pipeline is None:
        return {"error": "Kokoro TTS not initialized"}
    
    try:
        # Get voice (default to af_sky)
        voice = state.kokoro_voices.get(request.voice, 'af_sky')
        
        print(f"🔊 Generating TTS: '{request.text[:50]}...' with voice {voice}")
        
        # Generate audio using Kokoro
        # The pipeline returns a generator of (graphemes, phonemes, audio) tuples
        audio_chunks = []
        for _, _, audio in state.kokoro_pipeline(request.text, voice=voice):
            audio_chunks.append(audio)
        
        # Combine audio chunks
        if not audio_chunks:
            return {"error": "No audio generated"}
        
        combined_audio = np.concatenate(audio_chunks)
        
        # Convert to WAV bytes
        buffer = io.BytesIO()
        sf.write(buffer, combined_audio, 24000, format='WAV')
        buffer.seek(0)
        
        print(f"✓ TTS generated: {len(combined_audio)} samples")
        
        return Response(
            content=buffer.read(),
            media_type="audio/wav",
            headers={"Content-Disposition": "inline; filename=speech.wav"}
        )
        
    except Exception as e:
        print(f"TTS error: {e}")
        return {"error": str(e)}


@router.get("/tts/voices")
async def get_tts_voices():
    """Get available TTS voices."""
    if state.kokoro_pipeline is None:
        return {"available": False, "voices": []}
    
    return {
        "available": True,
        "voices": list(state.kokoro_voices.keys()),
        "default": "af_sky"
    }
