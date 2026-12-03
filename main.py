import os
import logging
from typing import Type

from dotenv import load_dotenv
import pyaudio
import sounddevice as sd
import assemblyai as aai
from assemblyai.streaming.v3 import (
    BeginEvent,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    TerminationEvent,
    TurnEvent,
)
from openai import OpenAI

load_dotenv()

# Configuration
DEBUG_MODE = False  # Set to True to see all logs and debug messages
FRAMES_PER_BUFFER = 800  # 50ms of audio at 16kHz
TTS_SAMPLE_RATE = 24000  # Text-to-Speech output: 24 kHz, 16-bit mono PCM

if DEBUG_MODE:
    logging.basicConfig(level=logging.INFO)
else:
    logging.basicConfig(level=logging.CRITICAL)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)

class AI_Assistant:
    def __init__(self):
        # Load keys from environment — never hardcode them
        self.assemblyai_api_key = os.getenv("ASSEMBLYAI_API_KEY")
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # Text-to-Speech settings, reused for every reply
        self.tts_config = aai.TTSConfig(
            voice_id="aai-kyla",  # Kyla
            language="english",
            sample_rate=TTS_SAMPLE_RATE,
        )

        self.client = None
        self.microphone_stream = None
        self.pyaudio_instance = None
        self.is_streaming = False

        # Conversation prompt
        self.full_transcript = [
            {"role": "system", "content": "You are a receptionist at a dental clinic. Be resourceful and efficient."},
        ]

        # Track conversation state for latency optimization
        self.is_processing = False
        self.running_transcript = ""   # Accumulates finalized transcripts
        self.latest_partial = ""       # Current partial transcript
        self.should_process_on_next_final = False

        global ai_assistant_instance
        ai_assistant_instance = self

    def start_transcription(self):
        self.client = RealTimeTranscriber(
            RealTimeTranscriberOptions(),
            api_key=self.assemblyai_api_key,
        )

        self.client.on(RealTimeEvents.Begin, on_begin)
        self.client.on(RealTimeEvents.Turn, on_turn)
        self.client.on(RealTimeEvents.Termination, on_terminated)
        self.client.on(RealTimeEvents.Error, on_error)

        self.client.connect(
            RealTimeParameters(
                sample_rate=16000,
                speech_model="assemblyai-stt-3-7-realtime-agent",
            )
        )

        self.pyaudio_instance = pyaudio.PyAudio()
        self.microphone_stream = self.pyaudio_instance.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=FRAMES_PER_BUFFER,
        )

        self.is_streaming = True
        try:
            while self.is_streaming:
                self.client.stream(
                    self.microphone_stream.read(FRAMES_PER_BUFFER, exception_on_overflow=False)
                )
        except OSError:
            pass  # Microphone stream was closed while stopping

    def stop_transcription(self):
        self.is_streaming = False
        if self.client:
            self.client.disconnect(terminate=True)
            self.client = None
        if self.microphone_stream:
            self.microphone_stream.stop_stream()
            self.microphone_stream.close()
            self.microphone_stream = None
        if self.pyaudio_instance:
            self.pyaudio_instance.terminate()
            self.pyaudio_instance = None

    def process_turn(self):
        complete_text = self.running_transcript
        if self.latest_partial:
            complete_text = f"{complete_text} {self.latest_partial}".strip()

        self.running_transcript = ""

        if complete_text.strip():
            self.generate_ai_response(complete_text)

    def generate_ai_response(self, transcript_text):
        self.is_processing = True
        self.stop_transcription()

        self.full_transcript.append({"role": "user", "content": transcript_text})
        print(f"\nPatient: {transcript_text}\n")

        stream = self.openai_client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=self.full_transcript,
            stream=True,
        )

        print("AI Receptionist: ", end="", flush=True)
        ai_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                ai_response += content
                print(content, end="", flush=True)
        print()

        self.generate_audio(ai_response)

        self.is_processing = False
        self.running_transcript = ""
        self.latest_partial = ""
        self.should_process_on_next_final = False
        self.start_transcription()

    def generate_audio(self, text):
        self.full_transcript.append({"role": "assistant", "content": text})

        # One session per reply: the bot stops listening while it speaks,
        # so no connection has to sit idle between turns.
        with aai.TTSSession(self.tts_config, api_key=self.assemblyai_api_key) as session:
            with sd.RawOutputStream(
                samplerate=TTS_SAMPLE_RATE, channels=1, dtype="int16"
            ) as speaker:
                for chunk in session.speak(text):  # raw 24 kHz 16-bit mono PCM
                    speaker.write(chunk)  # plays while the rest is still arriving


ai_assistant_instance = None

def on_turn(client: Type[RealTimeTranscriber], event: TurnEvent):
    if not event.transcript or ai_assistant_instance.is_processing:
        return

    ai_assistant_instance.latest_partial = event.transcript
    print(f"\r{event.transcript}", end="", flush=True)

    if event.end_of_turn:
        if ai_assistant_instance.should_process_on_next_final:
            # Final for a partial we already processed — ignore it
            ai_assistant_instance.should_process_on_next_final = False
            ai_assistant_instance.latest_partial = ""
        else:
            ai_assistant_instance.should_process_on_next_final = True
            ai_assistant_instance.process_turn()


def on_begin(client: Type[RealTimeTranscriber], event: BeginEvent):
    if DEBUG_MODE:
        logger.info(f"Session started: {event.id}")
    print("\n[Listening... Start speaking]")

def on_terminated(client: Type[RealTimeTranscriber], event: TerminationEvent):
    if DEBUG_MODE:
        logger.info(f"Session terminated: {event.audio_duration_seconds}s processed")

def on_error(client: Type[RealTimeTranscriber], error: RealTimeError):
    if DEBUG_MODE:
        logger.error(f"Streaming error: {error}")


if __name__ == "__main__":
    greeting = "Thank you for calling Vancouver dental clinic. My name is Sonny, how may I assist you?"
    print(f"AI Receptionist: {greeting}")

    ai_assistant = AI_Assistant()
    ai_assistant.generate_audio(greeting)

    try:
        ai_assistant.start_transcription()
        input()  # Keep the program running until interrupted
    except KeyboardInterrupt:
        if DEBUG_MODE:
            print("\nStopping...")
    finally:
        ai_assistant.stop_transcription()
