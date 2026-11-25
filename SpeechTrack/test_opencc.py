import os

# 必須在 llama_cpp 初始化之前設定
os.environ["GGML_VK_VISIBLE_DEVICES"] = "0"

import sys
import llama_cpp
from llama_cpp import Llama, LLAMA_SPLIT_MODE_NONE

print("目前使用的 Python 路徑:", sys.executable)
print("目前載入的 llama_cpp 路徑:", llama_cpp.__file__)
print("GPU 加速支援:", llama_cpp.llama_supports_gpu_offload())
model = Llama(
    model_path="models/Hy-MT2-1.8B-Q4_K_M.gguf",
    n_gpu_layers=-1,
    split_mode=LLAMA_SPLIT_MODE_NONE,
    main_gpu=0,
    n_ctx=2048,
    verbose=False
)

language = "Chinese"
text = "four billion."
# prompt = f"Translate the following segment into {language}, without additional explanation：{text}"
prompt = f"Translate the following text into {language}. Note that you should only output the translated result without any additional explanation:\n\n{text}"
# print(prompt)
# print("target: ", target)
# print("LANGUAGE_RELATION: ", language)
result = model.create_chat_completion(
    messages=[{"role": "user", "content": prompt}],
    temperature=0.0,
)
translation = result["choices"][0]["message"]["content"]
print(translation)