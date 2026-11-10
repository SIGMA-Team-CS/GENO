from groq import Groq
from dotenv import load_dotenv
import edge_tts
import asyncio
from audio.player import play_file
import os
#----------------------load Api KEY from .env file----------------------
load_dotenv()
#----------------------conect to the model------------------------------
client = Groq(api_key=os.getenv("GROQ_API_KEY"))#get variable API_KEY from .env file
#----------------------speech to text-----------------------------------
def sound_to_text(path_file):
  with open(path_file, "rb") as audio_file:
    transcription = client.audio.transcriptions.create(file=audio_file, model="whisper-large-v3",response_format="json", language=None)
  return transcription.text
#------------------------text to speech-------------------------------

async def say(text: str,language:str) -> None:
        

        # Implement the logic to convert text to speech and play it
        if language.startswith("e")or language.startswith("E"):
          voice= "en-US-AndrewMultilingualNeural"#en voice
        else: 
          voice = "ar-EG-ShakirNeural"  #ar voice
        tts = edge_tts.Communicate(
        text,
        voice,
        rate="-10%",
        pitch="-20Hz" ) # settings of voice

        await tts.save("audio.mp3")
        play_file("audio.mp3") 

        if os.path.exists("audio.mp3"):
            os.remove("audio.mp3")  # Clean up the temporary audio file    
#example for run 
asyncio.run(say("text","en"))
