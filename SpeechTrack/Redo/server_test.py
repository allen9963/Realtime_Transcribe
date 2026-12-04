
import wave
import uuid
from pathlib import Path
from datetime import datetime

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pathlib import Path
from dataclasses import dataclass, field
from fastapi.responses import FileResponse


app = FastAPI()

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2

OUTPUT_DIR = Path("recordings")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class Recording:
    """每條錄音連線各自保存待處理音訊與停止狀態。"""

    frames: asyncio.Queue[bytes | None] = field(
        default_factory=lambda: asyncio.Queue(MAX_AUDIO_FRAMES + 1)
    )
    stopping: bool = False
    disconnected: bool = False

    def discard_audio(self) -> None:
        """斷線時丟棄待處理音訊，喚醒等候封包的辨識工作。"""
        self.disconnected = True
        while not self.frames.empty():
            self.frames.get_nowait()
        self.frames.put_nowait(None)

class VADService:


@app.websocket("/v1/audio_transcribe")
async def record_audio(websocket: WebSocket):

    await websocket.accept()

    # 每個 WebSocket 建立獨立的 ID
    # stream_id = uuid.uuid4().hex
    stream_id = str(id(websocket))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    file_path = OUTPUT_DIR / f"{timestamp}_{stream_id}.wav"

    print(f"[{stream_id}] Connected")

    # 每個 WebSocket 建立自己的 WAV 錄音物件
    with wave.open(str(file_path), "wb") as recorder:

        recorder.setnchannels(CHANNELS)
        recorder.setsampwidth(SAMPLE_WIDTH)
        recorder.setframerate(SAMPLE_RATE)

        try:
            while True:

                # 等待目前 WebSocket 傳入音訊
                audio_data = await websocket.receive_bytes()

                # 確認音訊資料符合 PCM frame 大小
                if len(audio_data) % (CHANNELS * SAMPLE_WIDTH) != 0:
                    await websocket.close(code=1003)
                    break

                # 將音訊寫入自己的 WAV 檔案
                recorder.writeframes(audio_data)

        except WebSocketDisconnect:
            print(f"[{stream_id}] Disconnected")

    # 離開 with 時會自動關閉 WAV 檔案
    print(f"[{stream_id}] Saved: {file_path}")

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
@app.get("/")
async def serve_frontend():
    return FileResponse(FRONTEND_DIR / "dual_audio_websocket.html", media_type="text/html")

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1
    )
