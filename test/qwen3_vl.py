from smolvlm import run

INPUT = "dataset/webcam_20261219_170458_832263.mp4"  # Ảnh hoặc video, tính từ thư mục dự án
INTERVAL = 1.0  # Số giây giữa hai mẫu
MAX_FRAMES = None  # None để chạy hết video
DEVICE = None  # None tự chọn, hoặc "mps", "cuda", "cpu"
MAX_SIDE = 1024
MAX_NEW_TOKENS = 64
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROMPT = (
    "Describe the scene in one short sentence. What is being held? "
    "If a screen is visible, describe what is displayed on it separately "
    "from the objects outside it. Mention any visible flame and its location."
)


if __name__ == "__main__":
    run(MODEL, INPUT, INTERVAL, MAX_FRAMES, DEVICE, MAX_SIDE, MAX_NEW_TOKENS, PROMPT)
