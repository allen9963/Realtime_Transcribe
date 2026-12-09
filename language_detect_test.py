from langdetect import detect, DetectorFactory
import time
# from lingua import Language, LanguageDetectorBuilder

# # 1. 最簡單寫法：載入全部 75 種語言（預設為延遲載入，首次偵測時才載入模型）
# detector = LanguageDetectorBuilder.from_all_languages().build()
#
# # 2. 若想排除極冷門語言以減少誤判，可使用「排除法」
# detector_filtered = (
#     LanguageDetectorBuilder.from_all_languages_without(
#         Language.LATIN, Language.ESPERANTO, Language.YORUBA
#     )
#     .build()
# )
#
# # 3. 若伺服器記憶體極度受限（如低於 100MB），可開啟低準確度模式（僅載入核心模型）
# detector_low_mem = (
#     LanguageDetectorBuilder.from_all_languages()
#     .with_low_accuracy_mode()
#     .build()
# )
# DetectorFactory.seed = 0
start = time.time()
print(detect("这是一段简体中文测试文本。"))  # 'zh-cn'
# print(detector.detect_language_of("这是一段简体中文测试文本"))  # Language.FRENCH
print(time.time()-start)

start = time.time()
print(detect("這是一段繁體中文測試文本。"))  # 'zh-tw'
# print(detector.detect_language_of("這是一段繁體中文測試文本。"))  # Language.FRENCH
print(time.time()-start)

start = time.time()
print(detect("明日東京出張予定変更連絡確認願"))  # 'zh-tw'
# print(detector.detect_language_of("明日東京出張予定変更連絡確認願"))  # Language.FRENCH
print(time.time()-start)