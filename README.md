# Real-time AI voice bot in Python

Companion code for the AssemblyAI tutorial [Build a real-time AI voice bot in Python](https://www.assemblyai.com/blog/real-time-ai-voice-bot-python).

"Sonny" is an AI receptionist for a dental clinic that listens, thinks and talks back:

- **Speech-to-text:** AssemblyAI-STT-3.7-Realtime-Agent transcribes the caller in real time and detects the end of each turn.
- **LLM:** OpenAI (`gpt-4.1-mini`) writes the reply, streamed token by token.
- **Text-to-speech:** AssemblyAI-TTS-1 speaks the reply with the `aai-kyla` voice through a `TTSSession`.

## Quick start

1. Install PortAudio (needed by PyAudio):

   ```bash
   # macOS
   brew install portaudio
   # Debian/Ubuntu
   sudo apt install portaudio19-dev
   ```

2. Clone the repo and install the dependencies:

   ```bash
   git clone https://github.com/kelsey-aai/real-time-ai-voice-bot-python.git
   cd real-time-ai-voice-bot-python
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Configure your keys:

   ```bash
   cp .env.example .env
   # then set ASSEMBLYAI_API_KEY and OPENAI_API_KEY in .env
   ```

4. Run the bot and start talking. Press Enter to stop.

   ```bash
   python main.py
   ```

Use headphones so the bot doesn't hear itself. Set `DEBUG_MODE = True` at the top of `main.py` to see session logs.

## How it works

The bot stops listening while it thinks and speaks, then opens a new streaming session for the next turn. Each reply gets its own short `TTSSession`, and `sounddevice` plays the 24 kHz, 16-bit mono PCM as it arrives.

## Requirements

- Python 3.9+
- `assemblyai` 1.10.1 or newer (the release with the AssemblyAI-STT-3.7 model IDs and the Text-to-Speech client)
- A microphone and speakers

## Docs

- [Streaming speech-to-text](https://www.assemblyai.com/docs/streaming)
- [Text-to-speech voices](https://www.assemblyai.com/docs/tts/voices)
