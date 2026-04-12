import streamlit as st
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np
# Cấu hình giao diện
st.set_page_config(page_title="Hệ thống quản lý bãi đỗ xe thông minh", layout="centered")
st.title("Hệ thống quản lý bãi đỗ xe thông minh tại ICTU")
# Tải mô hình 
@st.cache_resource
def load_model():
    return YOLO('best.pt') 

model = load_model()
# Menu lựa chọn
option = st.sidebar.selectbox("Chọn chế độ:", ("Tải ảnh lên", "Dùng Camera"))
if option == "Tải ảnh lên":
    uploaded_file = st.file_uploader("Chọn một tấm ảnh...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        results = model(img_array, classes=[0]) # Nhận diện ô tô
        res_plotted = results[0].plot()
        st.image(res_plotted, caption='Kết quả từ YOLO 26', use_column_width=True)
        
elif option == "Dùng Camera":
    img_file_buffer = st.camera_input("Chụp ảnh từ Camera để test")
    # Phải thụt lề dòng if này vào bằng với dòng camera_input ở trên
    if img_file_buffer is not None:
        img = Image.open(img_file_buffer)
        img_array = np.array(img)
        results = model(img_array) 
        res_plotted = results[0].plot()
        st.image(res_plotted, caption='Kết quả Camera', use_container_width=True)