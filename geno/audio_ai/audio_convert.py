from groq import Groq
from dotenv import load_dotenv
import edge_tts
import os

#----------------------load Api KEY from .env file----------------------
load_dotenv()

#----------------------conect to the model------------------------------
_client = None

def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return _client

DEFAULT_STT_PROMPT = (
    "أوامر صوتية باللهجة المصرية لمساعد كمبيوتر: "
    "افتح، اقفل، جوجل كروم، فايرفوكس، يوتيوب، تاب جديدة، الإعدادات، اللغة، الآلة الحاسبة، "
    "ابحث عن، اضغط إنتر، الصوت، السطوع، واي فاي، بلوتوث، تذكير، نعم، لا، "
    "أسامة الزيرو، Elzero، Chrome، Firefox، YouTube، VS Code، Terminal."
)


#----------------------speech to text-----------------------------------
def sound_to_text(path_file):
    client = _get_client()
    stt_prompt = os.getenv("GENO_STT_PROMPT", DEFAULT_STT_PROMPT).strip()
    with open(path_file, "rb") as audio_file:
        kwargs = {
            "file": audio_file,
            "model": "whisper-large-v3",
            "response_format": "json",
            "language": "ar",
            "temperature": 0.0,
        }
        if stt_prompt:
            kwargs["prompt"] = stt_prompt
        transcription = client.audio.transcriptions.create(**kwargs)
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
