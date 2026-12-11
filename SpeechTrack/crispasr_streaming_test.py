from crispasr import Session, load_audio, set_gpu_backend
import time
import os
# MODEL_PATH = "models/qwen3-asr-0.6b-q4_k.gguf"
MODEL_PATH = "models/cohere-transcribe-2-q4_k.gguf"
# MODEL_PATH = "models/cohere-transcribe-2-q4_k.gguf",
AUDIO_PATH = "audio/20260408140049_20m_3.wav"

FEED_MS = 32

# 串流入口需要 16 kHz 單聲道 PCM。load_audio() 預設即為此格式。
audio = load_audio(AUDIO_PATH)
chunk_size = audio.sample_rate * FEED_MS // 1000

# 範例使用 Vulkan wheel，開啟模型前先設定 GPU 偏好。
set_gpu_backend("vulkan")
os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"

with Session(
    MODEL_PATH,
    n_threads=4,
    use_gpu=True,
) as session:

    print("Streaming kind:", session.stream_kind())

    # 實際開啟串流。原生程式庫不支援時會拋出 RuntimeError。
    with session.stream_open(
        step_ms=500,
        length_ms=5000,
        keep_ms=200,
    ) as stream:

        # 只顯示更新過的暫時結果。
        last_counter = -1
        start = time.time()
        for offset in range(0, len(audio.samples), chunk_size):

            chunk = audio.samples[offset:offset + chunk_size]
            # print(f"{offset // audio.sample_rate} ~ {(offset + chunk_size) // audio.sample_rate}")
            # print("Now processed audio length:")

            status = stream.feed(chunk)
            # print(f"status: {status}")
            if status == 1:

                result = stream.get_text()
                print(f"Result: {result}")
                if result["counter"] != last_counter:
                    print("Partial:", result["text"])
                    last_counter = result["counter"]
                print(f"Cost Time: {time.time() - start}")
                print("===================================")
                start = time.time()
        # 音訊餵完後，處理緩衝區內剩餘的資料。
        stream.flush()

        result = stream.get_text()
        print("Flushed:", result["text"])
        # for offset in range(0, 160000, chunk_size):
        #
        #     chunk = audio.samples[offset:offset + chunk_size]
        #     print(f"{offset // audio.sample_rate} ~ {(offset + chunk_size) // audio.sample_rate}")
        #     # print("Now processed audio length:")
        #     start = time.time()
        #     status = stream.feed(chunk)
        #     print(f"status: {status}")
        #     if status == 1:
        #
        #         result = stream.get_text()
        #         print(f"Result: {result}")
        #         if result["counter"] != last_counter:
        #             print("Partial:", result["text"])
        #             last_counter = result["counter"]
        #         print(f"Cost Time: {time.time() - start}")
        #         print("===================================")
        # stream.flush()
        #
        # result = stream.get_text()
        # print("Flushed:", result["text"])


# from crispasr import Session, load_audio, set_gpu_backend
# import os
# import time
# import unicodedata
# import opencc
# converter = opencc.OpenCC('s2t.json')
# set_gpu_backend("vulkan")
# os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"
#
# model_path = "models/ggml-small.bin"
# audio = load_audio("audio/20260408140049_20m_3.wav")
# samples_per_chunk = audio.sample_rate // 10  # 100 ms
#
#
# def common_prefix_end(previous: str, current: str) -> int:
#     """找共同前綴。中文可逐字確認，連在一起的英數字保留整詞。"""
#     print(f"previous: {previous}, current: {current}")
#     max_len = min(len(previous), len(current))
#     for i in range(max_len, 0, -1):
#         if previous[-i:] == current[:i]:
#             return i
#     return 0
#     # end = 0
#     # for left, right in zip(previous, current):
#     #     if left != right:
#     #         break
#     #     end += 1
#
#     def joins_word(char: str) -> bool:
#         return char in "'’" or char.isalnum() and not unicodedata.name(char, "").startswith(
#             ("CJK ", "HIRAGANA ", "KATAKANA ")
#         )
#
#     if end and any(end < len(text) and joins_word(text[end]) for text in (previous, current)):
#         while end and joins_word(current[end - 1]):
#             end -= 1
#     return end
#
#
# previous_str = ""
# confirmed_text = ""
# final_str = ""
# previous_tail = ""
# with Session(model_path, backend="whisper", n_threads=4, use_gpu=True) as session:
#     with session.stream_open(step_ms=1000, length_ms=4000, language="zh") as stream:
#         start_time = time.time()
#         for start in range(0, 160000, samples_per_chunk):
#             chunk = audio.samples[start:start + samples_per_chunk]
#
#             if stream.feed(chunk) == 1:
#                 partial = stream.get_text()
#                 # end = common_prefix_end(previous_str, partial)
#                 text = converter.convert(partial['text'].strip())
#                 # tail = text[len(confirmed_text):]
#                 print(f"{text}")
#                 end = common_prefix_end(confirmed_text, text)
#                 print(end)
#                 previous_tail = text[end:]
#                 common_len = 0
#                 for prev_item, curr_item in zip(previous_str, previous_tail):
#                     if prev_item != curr_item:
#                         break
#                     common_len += 1
#                 print(f"Common Length: {common_len}")
#                 confirmed_text += previous_str[:common_len]
#                 previous_str = previous_tail[common_len:]
#                 # end = common_prefix_end(confirmed_text, text)
#                 # print(f"END: {end}")
#                 # confirmed_text += text[:end]
#                 # previous_tail = text[end:]
#                 # previous_str = text[:end]
#
#                 # final_str += confirmed_text
#                 print(f"confirmed_text: {confirmed_text}    previous_tail: {previous_tail}")
#                 print(f"Cost Time: {time.time() - start_time}    [partial #{partial['counter']}] {text}")
#                 print("===========================")
#                 start_time = time.time()
#         stream.flush()
#         last_window = stream.get_text()
#         text = converter.convert(last_window['text'].strip())
#         end = common_prefix_end(confirmed_text, text)
#         confirmed_text += text[end:]
#         print(f"[last window] {text}")
#         print(confirmed_text)


# from crispasr import Session, load_audio, detect_language_pcm
# import time
# import os
# from crispasr._binding import _find_lib, LidMethod
# import soundfile as sf
# import time
# import numpy as np
# import wave
#
# data, samplerate = sf.read('audio/20260408140049_20m_3.wav')
# print(type(bytearray(data)))
# print(type(data))
# print(type(np.frombuffer(bytearray(data), dtype=np.float64)[0]))
# os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"
#
# # audio = load_audio("audio/output.wav")
# with wave.open("audio/20260408140049_20m_3.wav", "rb") as wf:
#     # Read all frames as raw PCM bytes (excludes WAV headers)
#     audio = wf.readframes(wf.getnframes())
#
#     # Optional: check metadata needed to interpret the bytes
#     sample_rate = wf.getframerate()
#     channels = wf.getnchannels()
#     sample_width = wf.getsampwidth()
#     # nframes = wf.getnframes()
# print(len(audio))
# print(f"sample_rate:{sample_rate}")
# print(f"channels:{channels}")
# print(f"sample_width:{sample_width}")
# # print(f"nframes:{nframes}")
# print(type(audio[0]))
# # library_path = _find_lib()
# file_only = False
# with Session("models/cohere-transcribe-2-q4_k.gguf",
#                 # lib_path=library_path,
#                 use_gpu=not file_only,
#              ) as session:
#     session.set_transcript_mode("clean")
#     session.set_word_timestamps(False)
#     # for offset in range(0, len(audio.samples), 16000):
#     #     start = time.time()
#     #     start_lid = time.time()
#     #     chunk = audio.samples[0:offset + 16000]
#     #     print(time.time() - start_lid)
#     #     # lid_result = detect_language_pcm(pcm=chunk, method=LidMethod.WHISPER ,model_path="models/ggml-tiny.bin")
#     #     lid_result = session.detect_language(pcm=np.frombuffer(bytearray(data), dtype=np.float64), method=3, lid_model_path="models/ecapa-lid-107-f16.gguf")
#     #     print(lid_result)
#     #     print(lid_result[0])
#     #     print(lid_result[1])
#     for offset in range(0, len(audio), 1024):
#         start = time.time()
#         chunk = audio[0:offset + 1024]
#         print(len(chunk))
#         if len(chunk) > 32000:
#             lid_result = session.detect_language(pcm=np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0, method=0,
#                                                  lid_model_path="models/ggml-tiny.bin")
#             print(lid_result)
#         print(time.time() - start)

        # segments = session.transcribe(
        #     chunk,
        #     sample_rate=audio.sample_rate,
        # )
        #
        # for segment in segments:
        #     print(segment.text)
        # print(f"[{len(chunk) // 16000}] Cost Time: {time.time() - start}")

# from crispasr import Session, load_audio, vad_slices
# import time
# import os
# from crispasr._binding import _find_lib
#
# os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"
# os.environ["CRISPASR_COHERE_V2_TIMESTAMPSS"] = "ctc"
# # audio = load_audio("audio/output.wav")
# audio = load_audio("audio/20260408140049_20m_3.wav")
# library_path = _find_lib()
# file_only = True
# with Session("models/cohere-transcribe-2-nano-q8_0.gguf",
#                 # lib_path=library_path,
#                 use_gpu=not file_only,
#              ) as session:
#     # for offset in range(0, len(audio.samples), 16000):
#     #     start = time.time()
#     #     chunk = audio.samples[0:offset + 16000]
#     #     segments = session.transcribe(
#     #         chunk,
#     #         sample_rate=audio.sample_rate,
#     #     )
#     #
#     #     for segment in segments:
#     #         print(segment.text)
#     #     print(f"[{len(chunk) // 16000}] Cost Time: {time.time() - start}")
#     spans = vad_slices(
#         audio.samples,
#         "models\\ggml-silero-v5.1.2.bin",
#         sample_rate=audio.sample_rate,
#         threshold=0.5,
#         min_speech_ms=250,
#         min_silence_ms=1500,
#         speech_pad_ms=200,
#         # max_chunk_duration_s=30.0,
#         n_threads=1,
#         lib_path=library_path,
#     )
#
#     vad_segments = []
#     segment_text = ""
#     for span in spans:
#         # CrispASR VAD 使用秒數，轉回取樣位置後裁切原始音訊。
#         start_sample = max(0, round(span.start * audio.sample_rate))
#         end_sample = min(audio.samples.size, round(span.end * audio.sample_rate))
#         if start_sample < end_sample:
#             segs = session.transcribe(audio.samples[start_sample:end_sample])
#             vad_segments.append({
#                 "start": round(start_sample / audio.sample_rate, 3),
#                 "end": round(end_sample / audio.sample_rate, 3),
#                 "text": session.transcribe(audio.samples[start_sample:end_sample]),
#             })
#             for t in segs:
#                 segment_text += t.text
#     # segments = session.transcribe_vad(audio.samples)
#
#     # print(vad_segments)
#     for seg in vad_segments:
#         print(seg)
#
#     segments = session.transcribe(audio.samples)
#     for segment in segments:
#         print(segment.text, [(w.text, w.start, w.end) for w in segment.words])
#     print(f"VAD: {segment_text}")