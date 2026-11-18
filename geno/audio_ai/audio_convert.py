from groq import Groq
from dotenv import load_dotenv
import edge_tts
import os

#----------------------load Api KEY from .env file----------------------
load_dotenv()

#----------------------conect to the model------------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

#----------------------speech to text-----------------------------------
def sound_to_text(path_file):
    with open(path_file, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            response_format="json",
            language=None
        )
    return transcription.text

#------------------------text to speech-------------------------------
async def say(text: str, language: str) -> str:

    if language.startswith(("e", "E")):
        voice = "en-US-AndrewMultilingualNeural"
    else:
        voice = "ar-EG-ShakirNeural"

    tts = edge_tts.Communicate(
        text,
        voice,
        rate="-10%",
        pitch="-20Hz"
    )

    output_file = "audio.mp3"
    await tts.save(output_file)

    return output_file

#------------------------audio cleanup-------------------------------
def delete_audio(path_file):
    if os.path.exists(path_file):
        os.remove(path_file)
