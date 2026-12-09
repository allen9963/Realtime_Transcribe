
import time
# import transcribe_cpp
from llama_cpp import Llama, LLAMA_SPLIT_MODE_NONE
from llama_cpp.llama_chat_format import format_chatml
llm = Llama(
    # model_path="models/Qwen3.5-2B-Q4_K_M.gguf",
    # model_path="models/translategemma-4b-it-Q4_K_M.gguf",
    # model_path="models/gemma-4-E2B-it-assistant.F16.gguf",
    # model_path="models/gemma-3-1b-it-Q4_K_M.gguf",
    # model_path="models/gemma-3-1b-it-Q8_0.gguf",
    # model_path="models/Qwen3-0.6B-Q4_K_M.gguf",
    # model_path="models/Index-Translate-2B.Q8_0.gguf",
    # model_path="models/madlad400-3b-mt-q4_k_m.gguf",
    # model_path="models/m2m100-418m-q8_0.gguf",
    # chat_format="llama-2"
    # chat_format="gemma",
    # model_path="models/gemma-4-E2B-it.Q8_0-pleQ4_K.gguf",
    # model_path="models/plamo-3-translate-0.8b-Q4_K_M.gguf",
    # model_path="models/Hy-MT2-1.8B-Q4_K_M.gguf",
    # model_path="models/Hy-MT2-1.8B-Q6_K.gguf",
    # model_path="models/Hy-MT2-1.8B-1.25Bit.gguf",
    # model_path="models/hy-mt3-1.8b-iq4_xs-imat.gguf",
    # model_path="models/plamo-3-translate-0.8b-Q4_K_M.gguf",
    # model_path="models/Hy-MT3-1.8B-Q4_K_M.gguf",
    # model_path="models/HY-MT1.5-1.8B.Q4_K_M.gguf",
    # model_path="models/Hy-MT3-1.8B.Q2_K.gguf",
    # model_path="models/Hy-MT3-1.8B.Q3_K_L.gguf",
    # model_path="models/gemma-3-270m-it-F16.gguf",
    # model_path="models/Qwen3.5-0.8B-Artemis-Q5_K_M.gguf",
    model_path="models/lingva-buslik-0.8b.Q4_0.gguf",
    n_gpu_layers=-1,  # -1 使用GPU, 0:CPU
    split_mode=LLAMA_SPLIT_MODE_NONE,
    main_gpu=0,
    n_ctx=1024,
    verbose=False,
    flash_attn=True,
)

print(llm.metadata.get("tokenizer.chat_template"))
# messages = [
#     {
#         "role": "system",
#         "content": ""
#     },
#     {
#         "role": "user",
#         "content": (
#             "Translate the following English source text to Portuguese:\n"
#             "English: I am a language model for european languages. \n"
#             "Portuguese: "
#         )
#     }
# ]
#
# formatted = format_chatml(messages=messages)
#
# print(formatted.prompt)
# print(repr(formatted.prompt))
# print(formatted.stop)
# print("===================")
start = time.time()
# text = "学英语，很多人叫我做翻译，我没时间。我可以把它介绍给我的老师和同事去做。而当时的想法，我觉得应该会挣钱。"
# trg_lang = "en"
# src_lang = "zh"
# # src_lang = "Chinese"
# # trg_lang = "English"
# text = "Today is March twenty six, twenty twenty one."
# text = "And um, and NVIDIA's market cap was eight billion dollars when Stripe launched in twenty eleven."
# text = "And um, and NVIDIA's market cap was nine billion dollars when Stripe launched in twenty eleven."
text = "That was a very big move for them, and when we went to the US as a family, I think the the key part that my parents always instilled upon me is."
# text = "Nine billion dollars."

# trg_lang = "zh"
# src_lang = "en"
src_lang = "English"
trg_lang = "Chinese"
# trg_lang = "Chinese, Mandarin(Traditional, Taiwan)"

# instruction = f"""You are a professional translator. Only translate the following text into {trg_lang} /no_think.
# """
# instruction = f"""Please translate the following text into {trg_lang} and output the translation directly without any explanation.
# # """
#
# user_input = f"Please translate the following text into {trg_lang} and output the translation directly without any explanation. \n\n{text}  \n/no_think"

# user_input = f"Please translate the following text into {trg_lang} and output the translation directly without any explanation. \n\n{text}"
# user_input = f"Translate the following segment into {trg_lang}, without additional explanation：{text}"
# user_input = f"Translate the following text into {trg_lang}. Note that you should only output the translated result without any additional explanation:\n\n{text}"
# user_input = f"Translate the following text into {trg_lang}. Note that you should only output the translated result without any additional explanation:{text}"
# user_input = f"<2{trg_lang}> {text}"
# user_input = f"Translate the following text into {trg_lang}. {text}"
# user_input = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\nTranslate the following English source text to Portuguese:\nEnglish: I am a language model for european languages. \nPortuguese: <|im_end|>\n<|im_start|>assistant\n"
# user_input = f"How are you?"
# print(user_input)
# user_input = f"Translate the {text} into {trg_lang}:\n\n"
prompt = (
    "<|plamo:tag|>dataset<|plamo:msg|>translation"
    "<|plamo:tag|>input"
    # "<|plamo:msg|>会議は来週の月曜日に変更されました。"
    f"<|plamo:msg|>{text}"
    "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ar<|plamo:msg|>"
)

messages=[
    # {"role": "system", "content": "[plamo-translate] target_lang=zh-hant form=polite"},
    {"role": "user", "content": prompt},
]

formatted = format_chatml(messages=messages)

print(formatted.prompt)
print(repr(formatted.prompt))
print(formatted.stop)
print("===================")


result = llm.create_chat_completion(
    messages=[
        # {"role": "system", "content": "[plamo-translate] target_lang=zh-hant form=polite"},
        {"role": "user", "content": prompt},
    ],
    temperature=0.0,
)


# result = llm.create_chat_completion(
#     messages = [
#       # {"role": "system", "content": instruction},
#       {
#           "role": "user",
#           "content": user_input
#       }
#     ],
#     # temperature=0.0,
#     # messages=[
#     #     {
#     #         "role": "user",
#     #         "content": [
#     #             {
#     #                 "type": "text",
#     #                 "source_lang_code": "en",
#     #                 "target_lang_code": "zh",
#     #                 "text": text
#     #             }
#     #         ],
#     #     }
#     # ]
# )


# result = llm.create_chat_completion(
#     messages = [
#       # {"role": "system", "content": instruction},
#       {
#           "role": "user",
#           "content": user_input
#       }
#     ],
#     temperature=1.0,
#     top_k = 64,
#     top_p = 0.95,
#     min_p = 0.0
#     # messages=[
#     #     {
#     #         "role": "user",
#     #         "content": [
#     #             {
#     #                 "type": "text",
#     #                 "source_lang_code": "en",
#     #                 "target_lang_code": "zh",
#     #                 "text": text
#     #             }
#     #         ],
#     #     }
#     # ]
# )

# result = llm.create_chat_completion(
#     messages = [
#       {"role": "system", "content": "[plamo-translate]\ntarget_lang=zh"},
#       {
#             "role": "user",
#             "content": text,
#       }
#     ],
#     temperature=0.0,
#     # chat_template_kwargs={
#     #
#     # },
#     max_tokens=512,
#     stop=["<|plamo:tag|>", "<|plamo:bos|>"]
#     # messages=[
#     #     {
#     #         "role": "user",
#     #         "content": [
#     #             {
#     #                 "type": "text",
#     #                 # "source_lang_code": src_lang,
#     #                 # "target_lang_code": trg_lang,
#     #                 "src_lang": src_lang,
#     #                 "tgt_lang": trg_lang,
#     #                 "text": text
#     #             }
#     #         ],
#     #     }
#     # ]
# )

print(result)
print(result['choices'][0]['message']['content'].strip())
print(time.time() - start)



# from crispasr import DiarizeMethod, DiarizeSegment, Session, diarize_segments, load_audio
# # text = "Today is March twenty six, twenty twenty one."
# # text = "And um, and NVIDIA's market cap was eight billion dollars when Stripe launched in twenty eleven."
# # # text = "And um, and NVIDIA's market cap was nine billion dollars when Stripe launched in twenty eleven."
# text = "That was a very big move for them, and when we went to the US as a family, I think the the key part that my parents always instilled upon me is."
# # text = "Nine billion dollars."
# # 預設讀成 16 kHz 單聲道 PCM，轉錄與說話者分段共用同一份音訊。
# # audio = load_audio("meeting.wav")
# with Session("models/m2m100-418m-q8_0.gguf") as session:
#     translate = session.translate_text(text=text,src_lang="en",tgt_lang="zh")
#     print(translate)
# #     segments = session.transcribe(audio.samples, sample_rate=audio.sample_rate)
# #
# # # 每個區間對應同一位置的 ASR 片段。
# # spans = [DiarizeSegment(t0=segment.start, t1=segment.end) for segment in segments]
# #
# # # VAD Turns 依語音時序分配說話者索引。
# # if spans and diarize_segments(spans, audio.samples, method=DiarizeMethod.VAD_TURNS):
# #     for segment, span in zip(segments, spans):
# #         speaker = "未分配" if span.speaker < 0 else f"Speaker {span.speaker + 1}"
# #         print(f"[{segment.start:.2f}–{segment.end:.2f}s] {speaker} {segment.text}")