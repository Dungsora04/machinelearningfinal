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

# =============================================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN (HÃY SỬA LẠI CHO ĐÚNG)
# =============================================================================
CRAFT_CODE_DIR = r"D:\Import\OCR\CRAFT-pytorch"
CRAFT_WEIGHTS_PATH = r"D:\Import\OCR\CRAFT-pytorch\craft_mlt_25k.pth"

# Đường dẫn model GRCNN của bạn
GRCNN_WEIGHTS_PATH = r"models\grcnn_best.pth"  # <--- Thay file .pth của GRCNN vào đây

VOCAB_FILE_PATH = r"vocab.txt"
TEST_IMAGE_PATH = r"test\1.png"

# =============================================================================
# 2. IMPORT THƯ VIỆN CRAFT
# =============================================================================
if CRAFT_CODE_DIR not in sys.path:
    sys.path.append(CRAFT_CODE_DIR)

try:
    from craft_utils import getDetBoxes, adjustResultCoordinates
    from imgproc import resize_aspect_ratio, normalizeMeanVariance
    from craft import CRAFT
except ImportError as e:
    print(f"❌ Lỗi Import CRAFT: {e}")
    sys.exit()

CONFIG = {
    'IMG_HEIGHT': 32,
    'DEVICE': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}


# =============================================================================
# 3. LOAD VOCAB
# =============================================================================
def load_vocab(path):
    with open(path, 'r', encoding='utf-8') as f:
        return "".join([line.strip('\n') for line in f.readlines()])


VOCAB = load_vocab(VOCAB_FILE_PATH)
# VOCAB = " " + VOCAB  # Fix lỗi shift text (nếu model GRCNN train giống CRNN)
idx2char = {idx + 1: char for idx, char in enumerate(VOCAB)}


# =============================================================================
# 4. ĐỊNH NGHĨA MODEL GRCNN
# =============================================================================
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


# Load GRCNN Weights
model_grcnn = GRCNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])
if os.path.exists(GRCNN_WEIGHTS_PATH):
    try:
        checkpoint = torch.load(GRCNN_WEIGHTS_PATH, map_location=CONFIG['DEVICE'])
        if 'model_state' in checkpoint:
            model_grcnn.load_state_dict(checkpoint['model_state'])
        else:
            model_grcnn.load_state_dict(checkpoint)
        model_grcnn.eval()
        print("✅ GRCNN Model Loaded.")
    except Exception as e:
        print(f"❌ Lỗi load weights GRCNN: {e}")
        sys.exit()
else:
    print(f"❌ Không tìm thấy file weights GRCNN tại: {GRCNN_WEIGHTS_PATH}")
    sys.exit()


# =============================================================================
# 5. LOAD CRAFT & HELPER FUNCTIONS
# =============================================================================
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
    print("✅ CRAFT Model Loaded.")


# --- HÀM MERGE THÔNG MINH (GIỮ NGUYÊN TỪ PHIÊN BẢN TRƯỚC) ---
def merge_boxes_smart(boxes, max_x_gap_ratio=1.2, max_y_diff=10):
    if len(boxes) == 0: return []
    sorted_boxes = sorted(boxes, key=lambda b: (b[1] // 10, b[0]))
    merged = []
    current_box = list(sorted_boxes[0])

    for i in range(1, len(sorted_boxes)):
        next_box = sorted_boxes[i]
        cx, cy, cw, ch = current_box
        nx, ny, nw, nh = next_box

        center_y_cur = cy + ch / 2
        center_y_next = ny + nh / 2

        if abs(center_y_cur - center_y_next) > max_y_diff:
            merged.append(tuple(current_box))
            current_box = list(next_box)
            continue

        gap = nx - (cx + cw)
        allowable_gap = ch * max_x_gap_ratio

        if gap < allowable_gap:
            new_x = min(cx, nx)
            new_y = min(cy, ny)
            new_w = max(cx + cw, nx + nw) - new_x
            new_h = max(cy + ch, ny + nh) - new_y
            current_box = [new_x, new_y, new_w, new_h]
        else:
            merged.append(tuple(current_box))
            current_box = list(next_box)

    merged.append(tuple(current_box))
    return merged


# --- HÀM DỰ ĐOÁN DÙNG GRCNN (THAY ĐỔI CHÍNH Ở ĐÂY) ---
def predict_grcnn_smart(pil_img):
    img = pil_img.convert('L')
    w, h = img.size

    # Resize & Padding chuẩn
    target_h = 32
    new_w = int(w * (target_h / h))
    img = img.resize((new_w, target_h), Image.Resampling.LANCZOS)

    min_w = 64
    if new_w < min_w:
        padding_img = Image.new('L', (min_w, target_h), 255)
        padding_img.paste(img, (0, 0))
        img = padding_img
        new_w = min_w

    # Chuẩn hóa (Giống CRNN)
    img_np = np.array(img, dtype=np.float32)
    img_np = img_np / 255.0
    img_np = (img_np - 0.5) / 0.5
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        # --- CHẠY QUA GRCNN ---
        preds = model_grcnn(img_tensor).permute(1, 0, 2)

        probs = F.softmax(preds, dim=2)
        max_probs, _ = torch.max(probs, dim=2)
        conf = float(torch.mean(max_probs).item())

        # Decode
        arr = preds.argmax(2).detach().cpu().numpy()
        seq = arr[:, 0]
        decoded = []
        last = 0
        for idx in seq:
            if idx != 0 and idx != last:
                decoded.append(idx2char.get(int(idx), ''))
            last = idx

    return "".join(decoded), conf


# =============================================================================
# 6. PIPELINE CHÍNH (CRAFT -> MERGE -> GRCNN)
# =============================================================================
def run_pipeline(image_path):
    print(f"\nProcessing: {image_path}")
    if not os.path.exists(image_path):
        print("❌ Không tìm thấy ảnh!")
        return

    image = cv2.imread(image_path)

    # 1. CRAFT Detect
    mag_ratio = 2.0
    img_resized, target_ratio, size_heatmap = resize_aspect_ratio(image, 1280, interpolation=cv2.INTER_LINEAR,
                                                                  mag_ratio=mag_ratio)
    ratio_h = ratio_w = 1 / target_ratio
    x = normalizeMeanVariance(img_resized)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        y, _ = craft(x)
        score_text = y[0, :, :, 0].cpu().data.numpy()
        score_link = y[0, :, :, 1].cpu().data.numpy()

    boxes, polys = getDetBoxes(score_text, score_link,
                               text_threshold=0.5,
                               link_threshold=0.3,  # Để thấp vừa phải
                               low_text=0.25,
                               poly=False)

    boxes = adjustResultCoordinates(boxes, ratio_w, ratio_h)

    # Convert to Rect
    rect_boxes = []
    for box in boxes:
        poly = np.array(box).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        if w < 8 or h < 8: continue
        rect_boxes.append((x, y, w, h))

    print(f"CRAFT tìm thấy: {len(rect_boxes)} boxes.")

    # 2. SMART MERGE (Gộp box)
    rect_boxes = merge_boxes_smart(rect_boxes, max_x_gap_ratio=1.2, max_y_diff=10)
    print(f"Sau khi Merge: {len(rect_boxes)} boxes.")

    # 3. CẮT & NHẬN DIỆN (GRCNN)
    output_vis = image.copy()
    final_results = []
    h_orig, w_orig = image.shape[:2]

    for (x, y, w, h) in rect_boxes:
        pad_x = 10
        pad_y = 6
        nx = max(0, x - pad_x)
        ny = max(0, y - pad_y)
        nw = min(w_orig - nx, w + 2 * pad_x)
        nh = min(h_orig - ny, h + 2 * pad_y)

        crop_img = image[ny:ny + nh, nx:nx + nw]
        if crop_img.size == 0: continue

        pil_crop = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))

        # --- GỌI GRCNN ---
        text, conf = predict_grcnn_smart(pil_crop)

        if len(text) > 1 and conf > 0.1:
            final_results.append((text, conf))
            cv2.rectangle(output_vis, (nx, ny), (nx + nw, ny + nh), (0, 255, 0), 2)
            cv2.putText(output_vis, text, (nx, ny - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    plt.figure(figsize=(15, 12))
    plt.imshow(cv2.cvtColor(output_vis, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f"Result (CRAFT + GRCNN)")
    plt.show()

    print("\n--- GRCNN RESULTS ---")
    for i, (t, c) in enumerate(final_results):
        print(f"{i + 1}. {t} ({c:.2f})")


if __name__ == "__main__":
    run_pipeline(TEST_IMAGE_PATH)