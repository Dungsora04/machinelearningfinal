# =============================================================================
# HỆ THỐNG OCR END-TO-END (OPENCV + CRNN) - ALL IN ONE CELL
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import requests
import os
from PIL import Image
from io import BytesIO

# --- 1. CẤU HÌNH (CONFIG) ---
CONFIG = {
    'IMG_HEIGHT': 32,
    'DEVICE': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    # Đường dẫn file Vocab (Đảm bảo bạn đã giải nén dataset)
    'VOCAB_FILE': 'vocab.txt',
    # Đường dẫn file Model (Đảm bảo bạn đã train và lưu)
    'MODEL_PATH': 'models/crnn_best.pth'
}

print(f"⚙️ Đang chạy trên thiết bị: {CONFIG['DEVICE']}")

# --- 2. LOAD VOCAB & MAPPING ---
def load_vocab_file(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return "".join([line.strip('\n') for line in f.readlines()])
    except FileNotFoundError:
        print("⚠️ Cảnh báo: Không tìm thấy file vocab.txt! Đang sử dụng vocab mặc định (Tiếng Anh chuẩn).")
        import string
        return string.digits + string.ascii_letters + string.punctuation + " "

VOCAB = load_vocab_file(CONFIG['VOCAB_FILE'])
char2idx = {char: idx + 1 for idx, char in enumerate(VOCAB)}
idx2char = {idx + 1: char for idx, char in enumerate(VOCAB)}
print(f"✅ Vocab size: {len(VOCAB)}")

# --- 3. ĐỊNH NGHĨA MODEL CRNN ---
class CRNN(nn.Module):
    def __init__(self, num_chars, rnn_hidden_size=256):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 256, (4, 2), 1, 0), nn.ReLU(True)
        )
        self.lstm = nn.LSTM(256, rnn_hidden_size, bidirectional=True, batch_first=True)
        self.projection = nn.Sequential(
            nn.Linear(rnn_hidden_size * 2, rnn_hidden_size), nn.ReLU(True)
        )
        self.fc = nn.Linear(rnn_hidden_size, num_chars + 1)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2).permute(0, 2, 1)
        rnn_out, _ = self.lstm(conv)
        features = self.projection(rnn_out)
        output = self.fc(features)
        return F.log_softmax(output, dim=2)

# --- 4. KHỞI TẠO VÀ LOAD TRỌNG SỐ ---
model = CRNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])

if os.path.exists(CONFIG['MODEL_PATH']):
    print(f"🔄 Đang load model từ: {CONFIG['MODEL_PATH']}")
    checkpoint = torch.load(CONFIG['MODEL_PATH'], map_location=CONFIG['DEVICE'])
    # Hỗ trợ cả 2 kiểu lưu (chỉ state_dict hoặc full checkpoint)
    state_dict = checkpoint['model_state'] if 'model_state' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    print("✅ Model đã sẵn sàng!")
else:
    print(f"❌ LỖI: Không tìm thấy file model tại {CONFIG['MODEL_PATH']}")
    print("👉 Bạn cần train trước hoặc sửa lại đường dẫn MODEL_PATH.")

# --- 5. CÁC HÀM HỖ TRỢ DỰ ĐOÁN ---
def decode_text(logits):
    """Giải mã output của model"""
    preds = logits.argmax(2).detach().cpu().numpy()
    preds = preds[:, 0] # Lấy batch đầu tiên
    decoded = []
    last_idx = 0
    for idx in preds:
        if idx != 0 and idx != last_idx:
            decoded.append(idx2char[idx])
        last_idx = idx
    return "".join(decoded)

def predict_line_image(pil_img):
    """Dự đoán text từ 1 ảnh dòng đã cắt"""
    # Preprocess
    img = pil_img.convert('L')
    w, h = img.size
    ratio = w / float(h)
    new_w = int(CONFIG['IMG_HEIGHT'] * ratio)
    if new_w < 10: new_w = 10
    img = img.resize((new_w, CONFIG['IMG_HEIGHT']), Image.Resampling.BILINEAR)

    img_np = np.array(img, dtype=np.float32) / 255.0
    img_np = (img_np - 0.5) / 0.5
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    # Inference
    with torch.no_grad():
        preds = model(img_tensor).permute(1, 0, 2)
        text = decode_text(preds)

        # Tính độ tin cậy
        probs = F.softmax(preds, dim=2)
        max_probs, _ = torch.max(probs, dim=2)
        conf = torch.mean(max_probs).item()

    return text, conf

# --- 6. HÀM CHÍNH: OCR PIPELINE (CẮT DÒNG + ĐỌC) ---
def run_ocr_pipeline(image_source):
    print(f"\n🚀 Đang xử lý ảnh: {image_source[:50]}...")

    # 1. Load ảnh OpenCV
    if image_source.startswith('http'):
        response = requests.get(image_source)
        img_array = np.asarray(bytearray(response.content), dtype="uint8")
        img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    else:
        img_cv = cv2.imread(image_source)

    if img_cv is None:
        print("❌ Không đọc được ảnh!")
        return

    # 2. Xử lý ảnh để tìm dòng (Segmentation)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    # Nhị phân hóa
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Dilation để nối các chữ cái thành dòng
    # Kernel (25, 5): Nối ngang mạnh, nối dọc ít
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # Tìm contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Lọc nhiễu và lấy bounding box
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h > 10 and w > 20: # Bỏ qua nhiễu quá nhỏ
            boxes.append((x, y, w, h))

    # Sắp xếp box từ trên xuống dưới
    boxes.sort(key=lambda b: b[1])

    print(f"🔍 Tìm thấy {len(boxes)} vùng văn bản.")

    # 3. Duyệt từng box và nhận diện
    output_img = img_cv.copy()
    results = []

    for x, y, w, h in boxes:
        # Cắt ảnh (Crop) + Padding nhẹ
        pad = 3
        y1, y2 = max(0, y-pad), min(img_cv.shape[0], y+h+pad)
        x1, x2 = max(0, x-pad), min(img_cv.shape[1], x+w+pad)
        crop = img_cv[y1:y2, x1:x2]

        # Convert sang PIL để đưa vào model
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # Nhận diện
        text, conf = predict_line_image(pil_crop)

        if len(text) > 0: # Chỉ lấy nếu đọc ra chữ
            results.append(f"{text} ({conf:.0%})")

            # Vẽ lên ảnh
            cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(output_img, text, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 4. Hiển thị kết quả
    plt.figure(figsize=(15, 15))
    plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title("Kết quả OCR", fontsize=16)
    plt.show()

    print("\n📄 NỘI DUNG NHẬN DIỆN ĐƯỢC:")
    for line in results:
        print(f"- {line}")

# --- CHẠY THỬ NGHIỆM ---
# Thay link ảnh bên dưới bằng ảnh hóa đơn/văn bản bất kỳ
test_url = 'test/1.png'
run_ocr_pipeline(test_url)