import cv2
from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog # Thư viện để mở cửa sổ chọn file
# 1. Tải model YOLO 26
model = YOLO('best.pt')
def chon_anh_tu_may():
    # Khởi tạo cửa sổ ẩn của tkinter
    root = tk.Tk() #khởi tạo bộ khung của thư viện tkinter
    root.withdraw() # Ẩn cửa sổ chính đi, chỉ hiện hộp thoại chọn file
    # Hiện hộp thoại chọn ảnh
    duong_dan_anh = filedialog.askopenfilename(
        title="Chọn ảnh để nhận diện ô tô",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
    return duong_dan_anh
def test_voi_anh():
    # Gọi hàm để chọn file từ máy 
    path = chon_anh_tu_may()
    
    if not path:
        print("Bạn chưa chọn ảnh nào!")
        return

    # Đọc ảnh
    frame = cv2.imread(path)
    
    # AI nhận diện
    results = model(frame, classes=[2])
    annotated_frame = results[0].plot()