import os

# 必須在 llama_cpp 初始化之前設定
# os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"

# import sys
# import llama_cpp
# from llama_cpp import Llama, LLAMA_SPLIT_MODE_NONE
# import time
#
# print("目前使用的 Python 路徑:", sys.executable)
# print("目前載入的 llama_cpp 路徑:", llama_cpp.__file__)
# print("GPU 加速支援:", llama_cpp.llama_supports_gpu_offload())
# # model = Llama(
# #     model_path="models/Hy-MT2-1.8B-Q4_K_M.gguf",
# #     n_gpu_layers=-1,
# #     split_mode=LLAMA_SPLIT_MODE_NONE,
# #     main_gpu=0,
# #     n_ctx=2048,
# #     verbose=False
# # )
# model = Llama(
#     model_path="models/Hy-MT2-1.8B-Q4_K_M.gguf",
#     verbose=False,
#     enable_thinking=False,
#     n_gpu_layers=0
# )
#
# language = "Chinese"
# text = "four billion."
# # prompt = f"Translate the following segment into {language}, without additional explanation：{text}"
# prompt = f"Translate the following text into {language}. Note that you should only output the translated result without any additional explanation:\n\n{text}"
# # print(prompt)
# # print("target: ", target)
# # print("LANGUAGE_RELATION: ", language)
# start_time = time.time()
# result = model.create_chat_completion(
#     messages=[{"role": "user", "content": prompt}],
#     temperature=0.0,
# )
# translation = result["choices"][0]["message"]["content"]
# print(translation)
# print(time.time() - start_time)

from crispasr import Session, set_gpu_backend, load_audio
from crispasr._binding import _find_lib, vad_slices
import time
import soundfile as sf
import numpy as np

# 載入模型前設定程序層級的 GPU 後端偏好。
set_gpu_backend("cpu")
audio = load_audio("audio/20260408140049_20m_3.wav")
# 由 GGUF 中的模型資訊自動選擇 ASR 後端。
file_only = True
library_path = _find_lib()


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
    model_path="models/cohere-transcribe-2-nano-q8_0.gguf",
    # model_path="models/qwen3-asr-0.6b-q4_k.gguf",
    lib_path=library_path,
    # n_threads=4,
    use_gpu=not file_only,
    # flash_attn=True,
    n_gpu_layers=0 if file_only else None,
) as session:
    print("Streaming kind:", session.stream_kind())
    start_time = time.time()
    # segments = session.transcribe(audio.samples, sample_rate=audio.sample_rate)
    segments = session.transcribe(audio.samples, sample_rate=audio.sample_rate)
    # segments = session.transcribe_vad(
    #     audio.samples,
    #     "models/ggml-silero-v5.1.2.bin",
    #     sample_rate=16000,
    #     threshold=0.5,
    #     min_speech_duration_ms=250,
    #     min_silence_duration_ms=100,
    #     speech_pad_ms=30,
    #     chunk_seconds=30,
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
    for segment in segments:
        print(segment)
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