# =============================================================================
# HỆ THỐNG OCR END-TO-END (OPENCV + GRCNN + ENHANCEMENT) - ALL IN ONE CELL
# =============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt
import requests
import os
from PIL import Image, ImageEnhance # Thêm ImageEnhance để làm nét
from io import BytesIO

# --- 1. CẤU HÌNH (CONFIG) ---
CONFIG = {
    'IMG_HEIGHT': 32,
    'DEVICE': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    'VOCAB_FILE': 'vocab.txt', # Đảm bảo file tồn tại
    'MODEL_PATH': 'models/grcnn_best.pth' # Đường dẫn GRCNN
}

print(f"⚙️ Thiết bị: {CONFIG['DEVICE']}")

# --- 2. LOAD VOCAB ---
def load_vocab(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return "".join([line.strip('\n') for line in f.readlines()])
    except:
        print("⚠️ Cảnh báo: Không tìm thấy file Vocab!")
        import string
        return string.digits + string.ascii_letters + string.punctuation + " "

VOCAB = load_vocab(CONFIG['VOCAB_FILE'])
char2idx = {char: idx + 1 for idx, char in enumerate(VOCAB)}
idx2char = {idx + 1: char for idx, char in enumerate(VOCAB)}
print(f"✅ Vocab size: {len(VOCAB)}")

# --- 3. ĐỊNH NGHĨA MODEL GRCNN (Phải khớp với lúc Train) ---
class GatedConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(GatedConvLayer, self).__init__()
        self.conv_feature = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.conv_gate = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        feature = torch.tanh(self.bn(self.conv_feature(x)))
        gate = torch.sigmoid(self.conv_gate(x))
        return feature * gate

class GRCNN(nn.Module):
    def __init__(self, num_chars, input_channel=256):
        super(GRCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 256, (4, 2), 1, 0), nn.ReLU(True)
        )
        self.grcl_layers = nn.Sequential(
            GatedConvLayer(256, 256, kernel_size=(3, 1), padding=(1, 0)),
            nn.Dropout(0.2),
            GatedConvLayer(256, 256, kernel_size=(3, 1), padding=(1, 0)),
            nn.Dropout(0.2),
            GatedConvLayer(256, 256, kernel_size=(3, 1), padding=(1, 0)),
        )
        self.fc = nn.Linear(256, num_chars + 1)

    def forward(self, x):
        conv = self.cnn(x)
        grcl_out = self.grcl_layers(conv)
        features = grcl_out.squeeze(2).permute(0, 2, 1)
        output = self.fc(features)
        return F.log_softmax(output, dim=2)

# --- 4. LOAD WEIGHTS ---
model = GRCNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])

if os.path.exists(CONFIG['MODEL_PATH']):
    print(f"🔄 Đang load model: {CONFIG['MODEL_PATH']}")
    checkpoint = torch.load(CONFIG['MODEL_PATH'], map_location=CONFIG['DEVICE'])
    if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print("✅ Model đã sẵn sàng!")
else:
    print(f"❌ LỖI: Không tìm thấy file model tại {CONFIG['MODEL_PATH']}")

# --- 5. CÁC HÀM HỖ TRỢ DỰ ĐOÁN (CÓ LÀM NÉT) ---
def decode_text(logits):
    preds = logits.argmax(2).detach().cpu().numpy()
    preds = preds[:, 0]
    decoded = []
    last_idx = 0
    for idx in preds:
        if idx != 0 and idx != last_idx:
            decoded.append(idx2char[idx])
        last_idx = idx
    return "".join(decoded)

def predict_line_image(pil_img):
    """Dự đoán text từ 1 mảnh ảnh nhỏ"""
    # 1. Chuyển xám
    img = pil_img.convert('L')

    # 2. Resize giữ tỷ lệ
    w, h = img.size
    ratio = w / float(h)
    new_w = int(CONFIG['IMG_HEIGHT'] * ratio)
    if new_w < 10: new_w = 10

    # --- CẢI TIẾN: Dùng LANCZOS để ảnh mịn hơn khi resize ---
    img = img.resize((new_w, CONFIG['IMG_HEIGHT']), Image.Resampling.LANCZOS)

    # --- CẢI TIẾN: Tăng độ nét (Sharpen) ---
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0) # Tăng độ nét gấp đôi

    # Tăng tương phản nhẹ
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    # 3. Normalize
    img_np = np.array(img, dtype=np.float32) / 255.0
    img_np = (img_np - 0.5) / 0.5
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    # 4. Inference
    with torch.no_grad():
        preds = model(img_tensor).permute(1, 0, 2)
        text = decode_text(preds)

        probs = F.softmax(preds, dim=2)
        max_probs, _ = torch.max(probs, dim=2)
        conf = torch.mean(max_probs).item()

    return text, conf

# --- 6. MAIN PIPELINE (CÓ UPSCALING) ---
def run_ocr_pipeline(image_source):
    print(f"\n🚀 Đang xử lý: {image_source[:60]}...")

    # 1. Load ảnh
    if image_source.startswith('http'):
        response = requests.get(image_source)
        img_array = np.asarray(bytearray(response.content), dtype="uint8")
        img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    else:
        img_cv = cv2.imread(image_source)

    if img_cv is None:
        print("❌ Lỗi đọc ảnh!")
        return

    # --- CẢI TIẾN: UPSCALING (Phóng to ảnh gốc gấp 3 lần) ---
    # Điều này cực kỳ quan trọng để cắt được các dòng chữ nhỏ mà không bị vỡ
    scale_factor = 3.0
    if img_cv.shape[0] > 1500: scale_factor = 1.5 # Nếu ảnh quá to thì zoom ít thôi

    img_cv = cv2.resize(img_cv, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    print(f"ℹ️ Đã phóng to ảnh {scale_factor}x (Kích thước mới: {img_cv.shape})")

    # 2. Xử lý ảnh tìm dòng (Segmentation)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Adaptive Threshold (Tốt hơn Otsu cho ảnh chụp có bóng)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 15)

    # Dilation: Kernel to hơn vì ảnh đã phóng to
    # (60, 10): Nối ngang cực mạnh, nối dọc vừa phải
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 10))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # Tìm contours
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # Lọc rác (số pixel cũng phải nhân theo scale)
        if h > 20 and w > 60 and h < img_cv.shape[0]/2:
            boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[1]) # Sắp xếp từ trên xuống

    print(f"🔍 Tìm thấy {len(boxes)} dòng văn bản.")

    # 3. Duyệt và nhận diện
    output_img = img_cv.copy()
    results = []

    for x, y, w, h in boxes:
        # Cắt ảnh + Padding
        pad = 8
        y1, y2 = max(0, y-pad), min(img_cv.shape[0], y+h+pad)
        x1, x2 = max(0, x-pad), min(img_cv.shape[1], x+w+pad)
        crop = img_cv[y1:y2, x1:x2]

        # Convert sang PIL
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # Nhận diện (Hàm này đã có Sharpen)
        text, conf = predict_line_image(pil_crop)

        if len(text) > 1 and conf > 0.3:
            results.append(f"{text} ({conf:.0%})")

            # Vẽ khung (nét dày hơn vì ảnh to)
            cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
            cv2.putText(output_img, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    # 4. Hiển thị (Resize nhỏ lại để hiển thị vừa màn hình Colab)
    display_h = 800
    display_scale = display_h / output_img.shape[0]
    display_w = int(output_img.shape[1] * display_scale)
    viz_img = cv2.resize(output_img, (display_w, display_h))

    plt.figure(figsize=(15, 15))
    plt.imshow(cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title("Kết quả OCR (Enhanced)", fontsize=16)
    plt.show()

    print("\n📄 KẾT QUẢ CHI TIẾT:")
    for line in results:
        print(f"- {line}")

# --- CHẠY THỬ NGHIỆM ---
test_url = 'test/1.png'
# test_url = 'https://globalnews.ca/wp-content/uploads/2017/09/17134267-e1505599653438.jpg?quality=65&strip=all'
run_ocr_pipeline(test_url)