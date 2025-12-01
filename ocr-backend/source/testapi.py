import requests

# --- CẤU HÌNH ---
img_path = 'test/1.png'  # Đổi tên ảnh của bạn ở đây
base_url = 'http://localhost:5000/ocr'
modes = ['cv-grcnn', 'cv-crnn', 'east-grcnn', 'east-crnn']

# --- HÀM IN KẾT QUẢ ---
def print_full_results(mode_name, data):
    print(f"\n{'='*20} {mode_name.upper()} {'='*20}")
    
    if not data or len(data) == 0:
        print("📭 Không tìm thấy chữ nào.")
        return

    # In tiêu đề bảng
    print(f"{'STT':<4} | {'TEXT (Nội dung)':<40} | {'ĐỘ TIN CẬY'}")
    print("-" * 65)

    # In từng dòng
    for i, item in enumerate(data):
        text = item['text']
        conf = item['confidence']
        print(f"{i+1:<4} | {text:<40} | {conf:.1%}")
    
    print("-" * 65)
    print(f"📊 TỔNG CỘNG: {len(data)} dòng\n")

# --- CHẠY VÒNG LẶP TEST ---
for mode in modes:
    url = f"{base_url}/{mode}"
    print(f"🚀 Đang gọi API: {mode}...")
    
    try:
        with open(img_path, 'rb') as f:
            response = requests.post(url, files={'file': f}).json()
            
            if 'error' in response:
                print(f"❌ Lỗi từ Server: {response['error']}")
            else:
                # Gọi hàm in toàn bộ dữ liệu
                print_full_results(mode, response['data'])
                
    except Exception as e:
        print(f"❌ Lỗi kết nối: {e}")