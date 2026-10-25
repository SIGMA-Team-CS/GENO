from pathlib import Path
import sounddevice as sd
import sherpa_onnx

M = Path(__file__).parent / "sherpa-onnx-streaming-zipformer-en-2023-06-21"

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=str(M / "tokens.txt"),
    encoder=str(M / "encoder-epoch-99-avg-1.int8.onnx"),
    decoder=str(M / "decoder-epoch-99-avg-1.onnx"),
    joiner=str(M / "joiner-epoch-99-avg-1.int8.onnx"),
    num_threads=2,
    sample_rate=16000,
    feature_dim=80,
    enable_endpoint_detection=True,
    rule1_min_trailing_silence=2.4,
    rule2_min_trailing_silence=1.2,
    rule3_min_utterance_length=300,
    decoding_method="greedy_search",
)

def on_command(text):
    print(f"\n>> COMMAND: {text}")  # send this to your LLM / command layer

SR = 16000
stream = recognizer.create_stream()
last = ""
print("Listening... (Ctrl+C to quit)")

with sd.InputStream(channels=1, dtype="float32", samplerate=SR) as mic:
    while True:
        samples, _ = mic.read(int(0.1 * SR))
        stream.accept_waveform(SR, samples.reshape(-1))
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        text = recognizer.get_result(stream).lower()
        if text != last:
            last = text
            print("\r" + text + " " * 10, end="", flush=True)
        if recognizer.is_endpoint(stream):
            if text:
                on_command(text)
            recognizer.reset(stream)
            last = ""
