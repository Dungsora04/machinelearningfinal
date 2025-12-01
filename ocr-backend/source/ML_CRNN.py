import sys
import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt
from collections import OrderedDict

# --- 1. CẤU HÌNH ĐƯỜNG DẪN ---
CRAFT_CODE_DIR = r"D:\Import\OCR\CRAFT-pytorch"
CRAFT_WEIGHTS_PATH = r"D:\Import\OCR\CRAFT-pytorch\craft_mlt_25k.pth"
CRNN_WEIGHTS_PATH = r"models\crnn_best.pth"
VOCAB_FILE_PATH = r"vocab.txt"
TEST_IMAGE_PATH = r"test\1.png"

# --- 2. IMPORT CRAFT ---
if CRAFT_CODE_DIR not in sys.path:
    sys.path.append(CRAFT_CODE_DIR)

try:
    from craft_utils import getDetBoxes, adjustResultCoordinates
    from imgproc import resize_aspect_ratio, normalizeMeanVariance
    from craft import CRAFT
except ImportError as e:
    sys.exit()

CONFIG = {
    'IMG_HEIGHT': 32,
    'DEVICE': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}


# --- 3. LOAD VOCAB & FIX LỖI SHIFT ---
def load_vocab(path):
    with open(path, 'r', encoding='utf-8') as f:
        vocab_list = [line.strip('\n') for line in f.readlines()]
        return "".join(vocab_list)


VOCAB = load_vocab(VOCAB_FILE_PATH)
# VOCAB = " " + VOCAB  # Fix lỗi shift text
idx2char = {idx + 1: char for idx, char in enumerate(VOCAB)}


# --- MODEL CRNN ---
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
        self.projection = nn.Sequential(nn.Linear(rnn_hidden_size * 2, rnn_hidden_size), nn.ReLU(True))
        self.fc = nn.Linear(rnn_hidden_size, num_chars + 1)

    def forward(self, x):
        conv = self.cnn(x)
        conv = conv.squeeze(2).permute(0, 2, 1)
        rnn_out, _ = self.lstm(conv)
        features = self.projection(rnn_out)
        return F.log_softmax(self.fc(features), dim=2)


crnn = CRNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])
if os.path.exists(CRNN_WEIGHTS_PATH):
    checkpoint = torch.load(CRNN_WEIGHTS_PATH, map_location=CONFIG['DEVICE'], weights_only=False)
    if 'model_state' in checkpoint:
        crnn.load_state_dict(checkpoint['model_state'])
    else:
        crnn.load_state_dict(checkpoint)
    crnn.eval()
    print("✅ CRNN Loaded.")


# --- LOAD CRAFT ---
def copyStateDict(state_dict):
    if list(state_dict.keys())[0].startswith("module"):
        start_idx = 1
    else:
        start_idx = 0
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = ".".join(k.split(".")[start_idx:])
        new_state_dict[name] = v
    return new_state_dict


craft = CRAFT()
if os.path.exists(CRAFT_WEIGHTS_PATH):
    state_dict = torch.load(CRAFT_WEIGHTS_PATH, map_location=CONFIG['DEVICE'])
    craft.load_state_dict(copyStateDict(state_dict))
    craft.to(CONFIG['DEVICE'])
    craft.eval()
    print("✅ CRAFT Loaded.")


def predict_smart_crop(pil_img):
    img = pil_img.convert('L')
    w, h = img.size
    target_h = 32
    new_w = int(w * (target_h / h))
    img = img.resize((new_w, target_h), Image.Resampling.LANCZOS)

    min_w = 64
    if new_w < min_w:
        padding_img = Image.new('L', (min_w, target_h), 255)
        padding_img.paste(img, (0, 0))
        img = padding_img
        new_w = min_w

    img_np = np.array(img, dtype=np.float32)
    img_np = img_np / 255.0
    img_np = (img_np - 0.5) / 0.5
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        preds = crnn(img_tensor).permute(1, 0, 2)
        probs = F.softmax(preds, dim=2)
        max_probs, _ = torch.max(probs, dim=2)
        conf = float(torch.mean(max_probs).item())
        arr = preds.argmax(2).detach().cpu().numpy()
        seq = arr[:, 0]
        decoded = []
        last = 0
        for idx in seq:
            if idx != 0 and idx != last:
                decoded.append(idx2char.get(int(idx), ''))
            last = idx
    return "".join(decoded), conf


# --- 5. HÀM MERGE THÔNG MINH (Smart Merge) ---
def merge_boxes_smart(boxes, max_x_gap_ratio=1.5, max_y_diff=10):
    """
    Gộp box dựa trên tỷ lệ chiều cao của dòng chữ.
    max_x_gap_ratio: Hệ số nhân chiều cao. Nếu khoảng cách > chiều_cao * 1.5 -> Ngắt (tách cột).
    """
    if len(boxes) == 0: return []

    # Sắp xếp chặt chẽ hơn: Y (sai số 10px) rồi đến X
    sorted_boxes = sorted(boxes, key=lambda b: (b[1] // 10, b[0]))

    merged = []
    current_box = list(sorted_boxes[0])  # [x, y, w, h]

    for i in range(1, len(sorted_boxes)):
        next_box = sorted_boxes[i]

        # Lấy thông số box hiện tại
        cx, cy, cw, ch = current_box
        nx, ny, nw, nh = next_box

        # 1. Kiểm tra độ lệch dòng (Vertical Alignment)
        # Lấy tâm Y để so sánh chính xác hơn
        center_y_cur = cy + ch / 2
        center_y_next = ny + nh / 2

        if abs(center_y_cur - center_y_next) > max_y_diff:
            # Khác dòng -> Lưu box cũ, chuyển sang box mới
            merged.append(tuple(current_box))
            current_box = list(next_box)
            continue

        # 2. Tính khoảng cách ngang (Horizontal Gap)
        # gap = (Vị trí bắt đầu box sau) - (Vị trí kết thúc box trước)
        gap = nx - (cx + cw)

        # 3. NGƯỠNG ĐỘNG (DYNAMIC THRESHOLD)
        # Khoảng cách cho phép = chiều cao chữ * tỷ lệ (ví dụ 1.5 lần)
        # Chữ cao 20px thì khoảng cách 30px vẫn gộp. 50px (cột) thì ngắt.
        allowable_gap = ch * max_x_gap_ratio

        # Xử lý trường hợp chồng lấn (gap âm) hoặc khoảng cách nhỏ
        if gap < allowable_gap:
            # GỘP BOX
            new_x = min(cx, nx)
            new_y = min(cy, ny)
            new_w = max(cx + cw, nx + nw) - new_x
            new_h = max(cy + ch, ny + nh) - new_y

            current_box = [new_x, new_y, new_w, new_h]
        else:
            # Khoảng cách quá xa (có thể là chia cột) -> Ngắt
            merged.append(tuple(current_box))
            current_box = list(next_box)

    merged.append(tuple(current_box))
    return merged


# --- PIPELINE CHÍNH ---
def run_pipeline(image_path):
    print(f"\nProcessing: {image_path}")
    image = cv2.imread(image_path)

    # 1. CRAFT Detection
    mag_ratio = 2.0  # Giữ nguyên để bắt chữ nhỏ
    img_resized, target_ratio, size_heatmap = resize_aspect_ratio(image, 1280, interpolation=cv2.INTER_LINEAR,
                                                                  mag_ratio=mag_ratio)
    ratio_h = ratio_w = 1 / target_ratio
    x = normalizeMeanVariance(img_resized)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        y, _ = craft(x)
        score_text = y[0, :, :, 0].cpu().data.numpy()
        score_link = y[0, :, :, 1].cpu().data.numpy()

    # 2. Get Raw Boxes
    # Tăng link_threshold lên 0.3 để CRAFT không tự nối ẩu, để phần nối cho hàm Smart Merge lo
    boxes, polys = getDetBoxes(score_text, score_link,
                               text_threshold=0.5,
                               link_threshold=0.2,
                               low_text=0.22,
                               poly=False)

    boxes = adjustResultCoordinates(boxes, ratio_w, ratio_h)

    # Convert to Rect list
    rect_boxes = []
    for box in boxes:
        poly = np.array(box).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        if w < 8 or h < 8: continue
        rect_boxes.append((x, y, w, h))

    print(f"Original boxes: {len(rect_boxes)}")

    # 3. GỌI HÀM SMART MERGE
    # max_x_gap_ratio=1.2: Chỉ nối nếu khoảng trống < 1.2 lần chiều cao chữ
    # Điều này sẽ giữ lại khoảng trống giữa các cột (thường > 2 lần chiều cao)
    rect_boxes = merge_boxes_smart(rect_boxes, max_x_gap_ratio=1.2, max_y_diff=10)

    print(f"Merged boxes: {len(rect_boxes)}")

    # 4. Padding & Recognition
    output_vis = image.copy()
    final_results = []
    h_orig, w_orig = image.shape[:2]

    for (x, y, w, h) in rect_boxes:
        pad_x = 1  # Padding vừa phải sau khi đã merge chuẩn
        pad_y = 3
        nx = max(0, x - pad_x)
        ny = max(0, y - pad_y)
        nw = min(w_orig - nx, w + 2 * pad_x)
        nh = min(h_orig - ny, h + 2 * pad_y)

        crop_img = image[ny:ny + nh, nx:nx + nw]
        if crop_img.size == 0: continue

        pil_crop = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
        text, conf = predict_smart_crop(pil_crop)

        if len(text) > 1 and conf > 0.1:
            final_results.append((text, conf))
            # Vẽ Box
            cv2.rectangle(output_vis, (nx, ny), (nx + nw, ny + nh), (0, 255, 0), 2)
            cv2.putText(output_vis, text, (nx, ny - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    plt.figure(figsize=(15, 12))
    plt.imshow(cv2.cvtColor(output_vis, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f"Result (Smart Height-based Merge)")
    plt.show()

    print("\n--- RESULTS ---")
    for i, (t, c) in enumerate(final_results):
        print(f"{i + 1}. {t} ({c:.2f})")


if __name__ == "__main__":
    run_pipeline(TEST_IMAGE_PATH)