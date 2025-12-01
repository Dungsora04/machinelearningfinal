# =============================================================================
# FINAL TRUE BENCHMARK APP: CRAFT + (GRCNN vs CRNN)
# =============================================================================

import sys
import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image, ImageEnhance
from collections import OrderedDict
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# --- 1. CONFIGURATION ---
CRAFT_CODE_DIR = r"../CRAFT-pytorch"
CRAFT_WEIGHTS_PATH = r"../CRAFT-pytorch/craft_mlt_25k.pth"
GRCNN_WEIGHTS_PATH = r"models/grcnn_best (1).pth"
CRNN_WEIGHTS_PATH = r"models/crnn_best (1).pth"
VOCAB_FILE_PATH = r"vocab.txt"
TEST_DIR = 'test'

CONFIG = {
    'IMG_HEIGHT': 32,
    'DEVICE': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    'TEST_DIR': TEST_DIR
}

print(f"\n⚙️  SYSTEM STARTUP...")
print(f"⚙️  Device: {CONFIG['DEVICE']}")

# --- 2. PATH CHECKS ---
errors = []
if not os.path.exists(CRAFT_CODE_DIR): errors.append(f"❌ Missing CRAFT Code: {CRAFT_CODE_DIR}")
if not os.path.exists(CRAFT_WEIGHTS_PATH): errors.append(f"❌ Missing CRAFT Weights: {CRAFT_WEIGHTS_PATH}")
if not os.path.exists(GRCNN_WEIGHTS_PATH): errors.append(f"❌ Missing GRCNN Weights: {GRCNN_WEIGHTS_PATH}")
if not os.path.exists(CRNN_WEIGHTS_PATH): errors.append(f"❌ Missing CRNN Weights: {CRNN_WEIGHTS_PATH}")
if not os.path.exists(VOCAB_FILE_PATH): errors.append(f"❌ Missing Vocab File: {VOCAB_FILE_PATH}")

if errors:
    print("\n🛑 CRITICAL ERRORS:")
    for e in errors: print(e)
    sys.exit(1)

# --- 3. IMPORT CRAFT ---
if CRAFT_CODE_DIR not in sys.path:
    sys.path.append(CRAFT_CODE_DIR)

try:
    from craft_utils import getDetBoxes, adjustResultCoordinates
    from imgproc import resize_aspect_ratio, normalizeMeanVariance
    from craft import CRAFT
    print("✅ CRAFT Library Imported.")
except ImportError as e:
    print(f"❌ Error Importing CRAFT: {e}")
    sys.exit(1)

app = Flask(__name__)
CORS(app)

# --- 4. LOAD VOCAB (THE FIX FOR MISMATCH) ---
def load_vocab(path):
    with open(path, 'r', encoding='utf-8') as f:
        return "".join([line.strip('\n') for line in f.readlines()])

VOCAB = load_vocab(VOCAB_FILE_PATH)

# ⚠️ CRITICAL FIX: 
# Your 'crnn_best.pth' expects 98 classes. 
# VOCAB has 97 chars + 1 CTC blank = 98.
# If we add " " (space), it becomes 99, causing the crash.
# SO WE DO NOT ADD SPACE HERE.
# VOCAB = " " + VOCAB 

idx2char = {idx + 1: char for idx, char in enumerate(VOCAB)}

# --- 5. MODEL DEFINITIONS ---

# A. GRCNN Architecture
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
    def __init__(self, num_chars):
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

# B. CRNN Architecture (Restored)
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

# --- 6. LOAD MODELS ---
print("🔄 Loading Models...")

# 1. Load GRCNN
model_grcnn = GRCNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])
try:
    ckpt = torch.load(GRCNN_WEIGHTS_PATH, map_location=CONFIG['DEVICE'], weights_only=False)
    model_grcnn.load_state_dict(ckpt['model_state'] if 'model_state' in ckpt else ckpt)
    model_grcnn.eval()
    print("✅ GRCNN Model Ready")
except Exception as e:
    print(f"❌ Failed to load GRCNN: {e}")
    sys.exit(1)

# 2. Load CRNN
model_crnn = CRNN(num_chars=len(VOCAB)).to(CONFIG['DEVICE'])
try:
    ckpt = torch.load(CRNN_WEIGHTS_PATH, map_location=CONFIG['DEVICE'], weights_only=False)
    model_crnn.load_state_dict(ckpt['model_state'] if 'model_state' in ckpt else ckpt)
    model_crnn.eval()
    print("✅ CRNN Model Ready")
except Exception as e:
    print(f"❌ Failed to load CRNN: {e}")
    sys.exit(1)

# 3. Load CRAFT
def copyStateDict(state_dict):
    if list(state_dict.keys())[0].startswith("module"): start_idx = 1
    else: start_idx = 0
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = ".".join(k.split(".")[start_idx:])
        new_state_dict[name] = v
    return new_state_dict

craft = CRAFT()
try:
    state_dict = torch.load(CRAFT_WEIGHTS_PATH, map_location=CONFIG['DEVICE'], weights_only=False)
    craft.load_state_dict(copyStateDict(state_dict))
    craft.to(CONFIG['DEVICE'])
    craft.eval()
    print("✅ CRAFT Model Ready")
except Exception as e:
    print(f"❌ Failed to load CRAFT: {e}")
    sys.exit(1)

# --- 7. HELPER FUNCTIONS ---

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

def get_boxes_craft(image):
    mag_ratio = 1.5 
    img_resized, target_ratio, size_heatmap = resize_aspect_ratio(image, 1280, interpolation=cv2.INTER_LINEAR, mag_ratio=mag_ratio)
    ratio_h = ratio_w = 1 / target_ratio
    x = normalizeMeanVariance(img_resized)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        y, _ = craft(x)
        score_text = y[0, :, :, 0].cpu().data.numpy()
        score_link = y[0, :, :, 1].cpu().data.numpy()

    boxes, polys = getDetBoxes(score_text, score_link, text_threshold=0.6, link_threshold=0.3, low_text=0.3, poly=False)
    boxes = adjustResultCoordinates(boxes, ratio_w, ratio_h)
    rect_boxes = []
    for box in boxes:
        poly = np.array(box).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        if w < 8 or h < 8: continue
        rect_boxes.append((x, y, w, h))
    return merge_boxes_smart(rect_boxes)

# --- RECOGNITION FUNCTION (Supports BOTH models) ---
def recognize_text_line(pil_img, model_type='grcnn'):
    # Select the correct model
    model = model_grcnn if model_type == 'grcnn' else model_crnn
    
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

    # Enhance (Only for GRCNN usually, but fine for both in this pipeline)
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.5)

    img_np = np.array(img, dtype=np.float32)
    img_np = img_np / 255.0
    img_np = (img_np - 0.5) / 0.5
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(CONFIG['DEVICE'])

    with torch.no_grad():
        preds = model(img_tensor).permute(1, 0, 2)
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

# --- 8. API ROUTES ---

@app.route('/ocr/<model_type>', methods=['POST'])
def run_ocr(model_type):
    if model_type not in ['grcnn', 'crnn']:
        return jsonify({"error": "Invalid model type"}), 400

    if 'file' not in request.files: return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    img_array = np.frombuffer(file.read(), np.uint8)
    img_cv = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    print(f"📸 Processing Image using {model_type.upper()}...")
    
    # 1. Detection (Always CRAFT)
    boxes = get_boxes_craft(img_cv)
    print(f"🔍 CRAFT found {len(boxes)} boxes.")

    results = []
    h_orig, w_orig = img_cv.shape[:2]
    
    for x, y, w, h in boxes:
        pad_x, pad_y = 5, 3
        nx = max(0, x - pad_x)
        ny = max(0, y - pad_y)
        nw = min(w_orig - nx, w + 2 * pad_x)
        nh = min(h_orig - ny, h + 2 * pad_y)
        
        crop = img_cv[int(ny):int(ny+nh), int(nx):int(nx+nw)]
        if crop.size == 0: continue
        
        pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        
        # 2. Recognition (Pass model_type dynamically)
        text, conf = recognize_text_line(pil_crop, model_type)
        
        if len(text) > 0 and conf > 0.1:
            results.append({
                "box": [int(nx), int(ny), int(nw), int(nh)],
                "text": text,
                "confidence": float(conf)
            })
            
    return jsonify({"data": results})

# --- UTILS ROUTES ---
@app.route('/test-files', methods=['GET'])
def list_test_files():
    if not os.path.exists(CONFIG['TEST_DIR']):
        try: os.makedirs(CONFIG['TEST_DIR'])
        except: return jsonify([])
    files = [f for f in os.listdir(CONFIG['TEST_DIR']) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return jsonify(files)

@app.route('/test-images/<path:filename>')
def serve_test_image(filename):
    return send_from_directory(CONFIG['TEST_DIR'], filename)

if __name__ == '__main__':
    print("🚀 Server Starting on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)