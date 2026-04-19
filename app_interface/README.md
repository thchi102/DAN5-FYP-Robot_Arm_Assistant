# VLA Robot Arm Interface

## Speech-to-Text Feature 🎤

The application now includes full speech-to-text functionality with wake word detection!

### Prerequisites
```bash
# Install ffmpeg (required for audio processing)
sudo apt update && sudo apt install -y ffmpeg
```

### Quick Start
```bash
python app-interface/llm_server.py
```

### Features
- ✅ **OpenAI Whisper** for accurate speech recognition
- ✅ **Wake Word Detection** - configurable trigger word (default: "Hello")
- ✅ **Grammar & Spelling Correction** - automatic text cleanup
- ✅ **Multiple Audio Formats** - supports WAV, MP3, M4A, FLAC, WEBM, OGG, AAC
- ✅ **Real-time Transcription** - see your words as they're processed
- ✅ **Seamless LLM Integration** - corrected speech goes directly to the robot brain

### Models
- VLM: Gemma 3
- LLM: Qwen3 (tested but not good)

### Working on 
- prompt
- vlm 
- interaction with robot arm 

### Documentation
- [Blueprint](app-interface/blueprint.md) - Original specifications

### Dependency
- python 3.10
- packages in setup.bash
- or use uv 

## npm, nodejs
For formatting markdown text in the chat.
```
npm install -g marked
```