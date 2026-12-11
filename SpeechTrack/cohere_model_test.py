from crispasr import Session, set_gpu_backend, load_audio
from crispasr._binding import _find_lib, vad_slices
import time
import soundfile as sf
import numpy as np
import os

# 載入模型前設定程序層級的 GPU 後端偏好。
set_gpu_backend("cpu")
audio = load_audio("audio/20260408140049_20m_3.wav")
# 由 GGUF 中的模型資訊自動選擇 ASR 後端。
file_only = True
library_path = _find_lib()

os.environ["CRISPASR_COHERE_V2_TIMESTAMPS"] = "ctc"

def transcribe_samples(samples) -> str:
    """將 CrispASR 的文字片段依序合併成轉錄結果。"""
    if not samples.any():
        return ""
    segments = session.transcribe(samples, sample_rate=16000)
    return " ".join(segment.text for segment in segments if segment.text)
def on_progress(processed_samples, total_samples):
    if total_samples > 0:
        percent = processed_samples / total_samples * 100
        print(f"{percent:.1f}%")
with Session(
    # model_path="models/cohere-transcribe-2-nano-q8_0.gguf",
    # model_path="models/cohere-transcribe-2-q4_k.gguf",
    # model_path="models/qwen3-asr-0.6b-q4_k.gguf",
    model_path="models/cohere-transcribe-2-q4_k.gguf",
    lib_path=library_path,
    # n_threads=4,
    use_gpu=not file_only,
    # flash_attn=True,
    n_gpu_layers=0 if file_only else None,
) as session:
    session.set_transcript_mode("clean")
    session.set_word_timestamps(False)
    print("Streaming kind:", session.stream_kind())
    start_time = time.time()
    # segments = session.transcribe(audio.samples, sample_rate=audio.sample_rate)
    # segments = session.transcribe(audio.samples, sample_rate=audio.sample_rate)
    # segments = session.transcribe_vad(
    #     audio.samples,
    #     "models/ggml-silero-v5.1.2.bin",
    #     sample_rate=16000,
    #     threshold=0.5,
    #     min_speech_duration_ms=250,
    #     min_silence_duration_ms=100,
    #     speech_pad_ms=30,
    #     n_threads=4,
    #     language=None,
    # )
    # segments = session.transcribe_chunked(
    #     audio.samples,
    #     chunk_seconds=30,
    #     overlap_seconds=-1,
    #     sample_rate=16000,
    #     language=None,
    #     progress=on_progress,
    # )
    # audio, sample_rate = sf.read("audio/20260408140049_20m_3.wav", dtype="float32", always_2d=True)
    # samples = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    # spans = vad_slices(
    #     samples,
    #     "models/ggml-silero-v5.1.2.bin",
    #     sample_rate=sample_rate,
    #     threshold=0.5,
    #     min_speech_ms=250,
    #     min_silence_ms=100,
    #     speech_pad_ms=30,
    #     max_chunk_duration_s=30.0,
    #     n_threads=1,
    #     lib_path=library_path,
    # )
    #
    # segments = []
    # for span in spans:
    #     # CrispASR VAD 使用秒數，轉回取樣位置後裁切原始音訊。
    #     start_sample = max(0, round(span.start * sample_rate))
    #     end_sample = min(samples.size, round(span.end * sample_rate))
    #     if start_sample < end_sample:
    #         segments.append({
    #             "start": round(start_sample / sample_rate, 3),
    #             "end": round(end_sample / sample_rate, 3),
    #             "text": transcribe_samples(samples[start_sample:end_sample]),
    #         })
    for seg in session.transcribe(audio.samples):
        # print(seg)
        print(seg.text, [(w.text, w.start, w.end) for w in seg.words])
        # print(f"{segment['start']}~{segment['end']}: {segment['text']}")
    print(time.time() - start_time)

    # start_time = time.time()
    # spans = vad_slices(
    #     audio.samples,
    #     "models/ggml-silero-v5.1.2.bin",
    #     sample_rate=audio.sample_rate,
    #     threshold=0.5,
    #     min_speech_ms=250,
    #     min_silence_ms=100,
    #     speech_pad_ms=30,
    #     max_chunk_duration_s=30.0,
    #     n_threads=1,
    #     lib_path=library_path,
    # )
    #
    # segments = []
    # for span in spans:
    #     # CrispASR VAD 使用秒數，轉回取樣位置後裁切原始音訊。
    #     start_sample = max(0, round(span.start * audio.sample_rate))
    #     end_sample = min(audio.samples.size, round(span.end * audio.sample_rate))
    #     if start_sample < end_sample:
    #         segments.append({
    #             "start": round(start_sample / audio.sample_rate, 3),
    #             "end": round(end_sample / audio.sample_rate, 3),
    #             "text": transcribe_samples(audio.samples[start_sample:end_sample]),
    #         })
    # print("File Transcribe Cost Time: ", time.time() - start_time)
    # print(segments)

    # print(time.time() - start_time)

# import os
#
# st = "zh-cn"
# ts = "zh-tw"
#
# print("zh" in st)
# print("zh" in ts)