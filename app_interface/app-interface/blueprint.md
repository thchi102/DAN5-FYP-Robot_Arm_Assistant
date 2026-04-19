# VLA Robot Arm Interface Blueprint

## Project Overview
The goal is to develop an application interface that connects users with a VLA-driven (Vision-Language-Action) robot arm. The robot arm functions as a desktop assistant, performing tasks based on user input.

**Status**: ✅ **IMPLEMENTED** - All core features are fully functional and tested.

---

## 🎯 Key Features

### 1. Communication Interface
Users can communicate with the robot arm through multiple input methods:

#### Text Input ✅ **IMPLEMENTED**
- Direct text message input via web interface
- Real-time message composition
- Token count estimation
- Message history preservation
- Enter key to send (Shift+Enter for new line)

#### Voice Input ✅ **IMPLEMENTED**
- **Voice Recording**: Click-to-record functionality via 🎤 button
- **Wake Word Activation**: Configurable wake word detection (default: "Aurora")
- **Continuous Listening**: Automatic recording trigger on wake word detection
- **Audio Format Support**: WAV, MP3, M4A, FLAC, WEBM, OGG, AAC
- **Real-time Feedback**: Visual indicators for recording and listening states

#### Output ✅ **IMPLEMENTED**
- Text responses displayed in chat interface
- Transcription display for voice inputs
- System notifications and status messages
- Time-stamped messages

---

### 2. Speech-to-Text System ✅ **IMPLEMENTED**

#### Core STT Functionality
- **Engine**: OpenAI Whisper (base model)
- **Transcription**: High-accuracy speech recognition
- **Silence Detection**: Automatic detection of speech end
- **Real-time Display**: Transcribed text shown immediately

#### Text Processing Pipeline
1. **Audio Capture**: Browser MediaRecorder API
2. **File Upload**: Temporary storage on server
3. **Whisper Transcription**: Convert audio to text
4. **Grammar Correction**: TextBlob-based correction
   - Spelling correction
   - Typo correction
   - Sentence capitalization
   - Whitespace normalization
5. **LLM Processing**: Corrected text sent to language model
6. **Cleanup**: Automatic temporary file removal

#### Wake Word System
- **Configurable Word**: User-defined wake word
- **Continuous Mode**: Automatic restart after each recognition
- **Browser Integration**: Uses SpeechRecognition API
- **Status Indicators**: Visual feedback for listening state
- **Error Handling**: Graceful degradation on browser incompatibility

---

### 3. LLM Intelligence ✅ **IMPLEMENTED**

The LLM (Qwen3-8B via vLLM) serves as the central brain of the system:

#### Capabilities
1. **User Interaction**: Natural conversation and general queries
2. **Task Validation**: Evaluates physical feasibility for robot arm
3. **Instruction Translation**: Converts requests to robot commands
4. **Explanation**: Provides clear reasoning when tasks are impossible
5. **Context Awareness**: Maintains conversation history

#### Memory System
- **Conversation Buffer**: Rolling window of recent interactions
- **Configurable Window**: Adjustable context size (1-50 messages)
- **State Preservation**: Conversation history maintained across requests

---

### 4. Control Panel ✅ **IMPLEMENTED**

#### LLM Parameter Controls
- **Temperature**: 0.0 - 2.0 (controls creativity/randomness)
- **Context Window**: 1-50 messages (conversation history)
- **Input Token Limit**: 64-4096 tokens
- **Output Token Limit**: 64-4096 tokens
- **Think Mode**: Enable/disable reasoning display

#### Real-time Features
- Live token count estimation
- Visual slider for temperature adjustment
- Persistent settings (saved to localStorage)
- Immediate validation of token limits

---

### 5. Connection Status Panel ✅ **IMPLEMENTED**

#### LLM Connection Monitor
- **Status Indicator**: Online/Offline/Unknown with colored LED
- **Latency Display**: Round-trip time in milliseconds
- **Last Check Time**: Timestamp of most recent status check
- **Auto-refresh**: Periodic status updates (every 15 seconds)
- **Manual Refresh**: On-demand status check button
- **Connection Details**: Error messages and diagnostic information

#### Server Connectivity
- **API Base URL**: Configurable server endpoint
- **Link Sharing**: One-click copy of connection URL
- **Cross-device Support**: Mobile and tablet connectivity
- **CORS Enabled**: Full cross-origin support

---

### 6. User Interface ✅ **IMPLEMENTED**

#### Design
- Modern, dark-themed interface
- Responsive layout (desktop, tablet, mobile)
- Glassmorphism effects with gradients
- Smooth animations and transitions
- Professional typography (Space Grotesk, IBM Plex Mono)

#### Chat Interface
- Differentiated message bubbles (user, bot, system)
- Auto-scroll to latest message
- Message timestamps
- Empty state indicators
- Clear conversation button

#### Status Bar
- Real-time status updates
- Current mode indicators (Idle, Thinking, Recording, etc.)
- Wake word state
- Voice recording state
- LLM connection state
- Active API endpoint

---

## 🛠️ Technical Stack

### Frontend ✅ **IMPLEMENTED**
- **HTML5**: Semantic markup structure
- **CSS3**: Modern styling with custom properties
- **Vanilla JavaScript**: No framework dependencies
- **Browser APIs**:
  - MediaRecorder (audio recording)
  - SpeechRecognition (wake word detection)
  - Fetch API (server communication)
  - LocalStorage (settings persistence)

### Backend ✅ **IMPLEMENTED**
- **Framework**: FastAPI (Python)
- **Server**: Uvicorn ASGI server
- **LLM Integration**: LangChain with OpenAI-compatible API
- **Memory**: ConversationBufferWindowMemory
- **Speech-to-Text**: OpenAI Whisper
- **Text Processing**: TextBlob
- **Audio Handling**: Multiple format support

### Architecture
```
Client (Browser) ←→ FastAPI Server ←→ vLLM (Qwen3-8B)
       ↓                    ↓
  MediaRecorder      Whisper STT
  SpeechRecognition  TextBlob
```

---

## 📡 API Endpoints

### GET `/`
Returns the main HTML interface

### GET `/status`
**Response:**
```json
{
  "server_time": "ISO timestamp",
  "llm_connection": {
    "online": boolean,
    "latency_ms": number,
    "detail": "string"
  }
}
```

### POST `/chat`
**Request:**
```json
{
  "message": "string",
  "settings": {
    "temperature": 0.7,
    "context_window": 10,
    "input_tokens": 1024,
    "output_tokens": 512,
    "think_mode": false
  }
}
```
**Response:**
```json
{
  "response": "LLM response text"
}
```

### POST `/voice`
**Request:** multipart/form-data with audio file
**Response:**
```json
{
  "transcription": "Corrected speech-to-text",
  "response": "LLM response to command"
}
```

---

## 🌐 Connection Methods ✅ **IMPLEMENTED**

### Supported Platforms
- **Desktop**: Direct browser access
- **Mobile**: Same-network WiFi connection
- **Tablet**: Responsive web interface
- **Cross-platform**: Any device with modern browser

### Network Configuration
- **Host**: 0.0.0.0 (accessible on local network)
- **Port**: 8081 (FastAPI server)
- **CORS**: Enabled for all origins
- **Protocol**: HTTP (can be upgraded to HTTPS)

### Usage
1. Start server: `python llm_server.py`
2. Access locally: `http://localhost:8081`
3. Access from network: `http://<server-ip>:8081`
4. Mobile/tablet: Enter IP address in device browser

---

## 🚀 Quick Start Guide

### Installation
```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies (if needed)
pip install -r requirements.txt
```

### Running the Application
```bash
# Quick start with tests
./start_with_stt.sh

# Manual start
python llm_server.py
```

### Testing
```bash
# Verify speech-to-text setup
python test_whisper.py

# See correction examples
python demo_stt.py

# Test API manually
./test_api.sh
```

---

## 📋 Feature Implementation Checklist

### Core Functionality
- ✅ Text-based chat interface
- ✅ Voice recording and transcription
- ✅ Wake word detection system
- ✅ Speech-to-text with Whisper
- ✅ Grammar and typo correction
- ✅ LLM integration (Qwen3-8B)
- ✅ Conversation memory
- ✅ Real-time status monitoring

### User Controls
- ✅ Temperature adjustment (0.0-2.0)
- ✅ Context window size (1-50)
- ✅ Input token limit (64-4096)
- ✅ Output token limit (64-4096)
- ✅ Think mode toggle
- ✅ Wake word configuration
- ✅ Server URL configuration

### Interface Features
- ✅ Responsive design
- ✅ Dark theme with glassmorphism
- ✅ Message history
- ✅ Timestamp display
- ✅ Status indicators
- ✅ Error handling
- ✅ Settings persistence
- ✅ Clear conversation
- ✅ Token count display

### Backend Features
- ✅ FastAPI server
- ✅ CORS middleware
- ✅ Multiple endpoints
- ✅ File upload handling
- ✅ Temporary file management
- ✅ Error handling
- ✅ Health check endpoint
- ✅ Async operations

---

## 🔧 Configuration

### Environment Variables
```bash
VLLM_URL=http://localhost:8000/v1/chat/completions
VLLM_STATUS_URL=http://localhost:8000/ping
```

### Default Settings
```javascript
{
  temperature: 0.7,
  context_window: 10,
  input_tokens: 1024,
  output_tokens: 512,
  think_mode: false,
  wake_word: "Aurora"
}
```

### Whisper Configuration
- **Model**: base (can be changed to tiny/small/medium/large)
- **Language**: en-US
- **FP16**: Disabled for CPU compatibility

---

## 📊 System Requirements

### Server
- **OS**: Linux (Ubuntu recommended)
- **Python**: 3.11+
- **RAM**: 4GB+ (8GB recommended for Whisper)
- **Storage**: 2GB+ for models
- **GPU**: Optional (vLLM can use CPU)
- **ffmpeg**: Required for audio processing (install: `sudo apt install ffmpeg`)

### Client
- **Browser**: Chrome/Edge (for SpeechRecognition)
- **Network**: Same network as server
- **Microphone**: Required for voice input
- **Internet**: Initial download of Whisper model

---

## 🎨 User Interface Components

### Main Layout
1. **Header Bar**: Title and status pill
2. **Chat Panel**: Message history and input
3. **Control Panel**: LLM parameter controls
4. **Connection Panel**: Server configuration
5. **Status Panel**: LLM connection monitor
6. **Wake Word Panel**: Voice activation settings

### Interactive Elements
- Text input area with token counter
- Send button (primary action)
- Voice button (toggle recording)
- Clear button (reset conversation)
- Temperature slider (0.0-2.0)
- Number inputs (token limits)
- Toggle switches (think mode)
- Refresh button (LLM status)
- Wake word input and toggle

---

## 🔐 Security Considerations

### Current Implementation
- Open CORS policy (allow all origins)
- No authentication required
- Local network access only
- Temporary file cleanup

### Production Recommendations
- Implement authentication
- Restrict CORS to specific origins
- Add HTTPS support
- Rate limiting on endpoints
- Input validation and sanitization
- File size limits
- Session management

---

## 📚 Documentation

### Available Documentation
- **[SPEECH_TO_TEXT_DOCS.md](../SPEECH_TO_TEXT_DOCS.md)**: Complete STT implementation
- **[STT_IMPLEMENTATION_SUMMARY.md](../STT_IMPLEMENTATION_SUMMARY.md)**: Quick overview
- **[STT_CHECKLIST.md](../STT_CHECKLIST.md)**: Implementation verification
- **[README.md](../README.md)**: Project overview

### Code Documentation
- Inline docstrings in all functions
- Type hints throughout codebase
- Comments for complex logic
- API endpoint documentation

---

## 🐛 Troubleshooting

### Common Issues

**Wake word not detecting:**
- Check browser compatibility (Chrome/Edge only)
- Verify microphone permissions
- Ensure wake word is clear and distinct

**Audio not transcribing:**
- **Check ffmpeg installed**: Run `ffmpeg -version` to verify
- **Install ffmpeg if missing**: `sudo apt install -y ffmpeg`
- Check microphone access granted
- Verify Whisper model loaded
- Check server logs for errors
- Ensure audio file format supported

**LLM not responding:**
- Check vLLM server is running on port 8000
- Verify network connectivity
- Check `/status` endpoint
- Review server logs

**High latency:**
- Consider using smaller Whisper model (tiny)
- Check network speed
- Monitor server resources
- Reduce context window size

---

## 🔄 Workflow Examples

### Text Interaction
1. User types: "Pick up the blue cup"
2. System validates token count
3. Message sent to LLM
4. LLM processes and validates feasibility
5. Response displayed in chat

### Voice Interaction
1. User clicks 🎤 button
2. Browser requests microphone access
3. User speaks command
4. User clicks 🎤 to stop
5. Audio uploaded to server
6. Whisper transcribes to text
7. TextBlob corrects grammar/spelling
8. Corrected text sent to LLM
9. Transcription + response displayed

### Wake Word Interaction
1. User enables wake word listening
2. System continuously monitors audio
3. User says "Aurora, move the arm left"
4. Wake word detected → recording starts
5. Command recorded automatically
6. Audio processed through pipeline
7. Results displayed in chat

---

## 🎯 Future Enhancements

### Planned Features
- [ ] Text-to-speech (TTS) for responses
- [ ] Real-time streaming transcription
- [ ] Multi-language support
- [ ] Custom vocabulary/terminology
- [ ] Speaker identification
- [ ] Confidence scores for transcriptions
- [ ] Advanced grammar correction (with Java 17+)
- [ ] Voice activity detection (VAD)
- [ ] Noise cancellation
- [ ] Recording history playback

### Potential Improvements
- [ ] WebSocket for real-time updates
- [ ] Database for conversation history
- [ ] User authentication system
- [ ] Multiple user sessions
- [ ] Robot arm status display
- [ ] Video feed integration
- [ ] Task queue visualization
- [ ] Performance analytics
- [ ] Mobile app (React Native)
- [ ] Desktop app (Electron)

---

## 🏗️ System Architecture

### High-Level Overview
```
┌─────────────────────────────────────────────────────────┐
│                     Client (Browser)                     │
│  ┌──────────┐  ┌──────────┐  ┌────────────────────┐   │
│  │   HTML   │  │   CSS    │  │    JavaScript      │   │
│  │          │  │          │  │  - MediaRecorder   │   │
│  │ UI       │  │ Styling  │  │  - SpeechRecog     │   │
│  │ Structure│  │ Themes   │  │  - Fetch API       │   │
│  └──────────┘  └──────────┘  └────────────────────┘   │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP/HTTPS
                       ↓
┌─────────────────────────────────────────────────────────┐
│              FastAPI Server (Port 8081)                  │
│  ┌───────────────────────────────────────────────────┐  │
│  │  Endpoints: /, /chat, /voice, /status             │  │
│  │  - CORS middleware                                 │  │
│  │  - File upload handling                            │  │
│  │  - Conversation memory                             │  │
│  └───────────────────────────────────────────────────┘  │
│         │                │                │              │
│         ↓                ↓                ↓              │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐          │
│  │ Whisper  │    │ TextBlob │    │LangChain │          │
│  │   STT    │    │Correction│    │  Memory  │          │
│  └──────────┘    └──────────┘    └──────────┘          │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP API
                       ↓
┌─────────────────────────────────────────────────────────┐
│              vLLM Server (Port 8000)                     │
│  ┌───────────────────────────────────────────────────┐  │
│  │  Qwen3-8B Model                                    │  │
│  │  - Chat completions                                │  │
│  │  - Context management                              │  │
│  │  - Token generation                                │  │
│  └───────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### Data Flow
```
Voice Input:
Audio → MediaRecorder → Upload → Whisper → TextBlob → 
LangChain → vLLM → Response → Display

Text Input:
Input → Validate → LangChain → vLLM → Response → Display

Wake Word:
Audio → SpeechRecognition → Detect → Trigger Recording → 
[Voice Input Flow]
```

---

## 📝 Version History

### v1.0.0 (Current) - January 6, 2026
- ✅ Initial release
- ✅ Full speech-to-text implementation
- ✅ Wake word detection
- ✅ LLM integration
- ✅ Control panel
- ✅ Status monitoring
- ✅ Responsive UI
- ✅ Comprehensive documentation

---

## 📄 License & Credits

### Technologies Used
- **OpenAI Whisper**: Speech recognition
- **FastAPI**: Web framework
- **vLLM**: LLM serving
- **Qwen3-8B**: Language model
- **LangChain**: LLM orchestration
- **TextBlob**: Text processing

### Open Source Dependencies
See `requirements.txt` for complete list

---

## 🖥️ LLM Server Configuration (vLLM)

### Starting vLLM Server
```bash
jetson-containers run $(autotag vllm) python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-8B \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.5
```

### Clear Memory Cache (if needed)
```bash
sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'
```

### Server Information
- **Container**: dustynv/vllm
- **Port**: 8000
- **Base URL**: http://0.0.0.0:8000
- **API Compatibility**: OpenAI-compatible endpoints

### Available vLLM Routes

The vLLM server provides the following API endpoints:

#### Documentation & Info
- `GET /openapi.json` - OpenAPI specification
- `GET /docs` - Swagger UI documentation
- `GET /redoc` - ReDoc documentation
- `GET /version` - Server version information

#### Health & Status
- `GET /health` - Health check endpoint
- `GET /load` - Server load information
- `GET /ping`, `POST /ping` - Ping endpoint for connectivity
- `GET /metrics` - Prometheus metrics

#### Model Operations
- `GET /v1/models` - List available models
- `POST /tokenize` - Tokenize input text
- `POST /detokenize` - Convert tokens to text

#### LLM Endpoints (Used by Application)
- **`POST /v1/chat/completions`** ✅ Used for chat interface
- `POST /v1/completions` - Text completion
- `POST /v1/embeddings` - Generate embeddings
- `POST /pooling` - Pooling operations

#### Audio Processing
- `POST /v1/audio/transcriptions` - Audio transcription
- `POST /v1/audio/translations` - Audio translation

#### Classification & Ranking
- `POST /classify` - Text classification
- `POST /score`, `POST /v1/score` - Scoring
- `POST /rerank`, `POST /v1/rerank`, `POST /v2/rerank` - Reranking

#### Other
- `POST /invocations` - Generic invocations endpoint

**Note**: The application primarily uses `/v1/chat/completions` for LLM interactions and `/ping` for status monitoring.

---

## 📞 Support & Contact

### Getting Help
1. Check documentation files in the project
2. Review troubleshooting section above
3. Check server logs for detailed errors
4. Verify all prerequisites are installed

### Project Files
- Main server: `llm_server.py`
- Frontend: `templates/index.html`
- Tests: `test_whisper.py`, `demo_stt.py`
- Quick start: `start_with_stt.sh`

---

## ✅ Implementation Complete

**All blueprint requirements have been successfully implemented and tested.**

Last Updated: January 6, 2026
