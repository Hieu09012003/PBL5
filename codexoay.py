from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import numpy as np
import os
import cv2

# 1. Cấu hình các thông số biến đổi (Augmentation)
# Đây là bước quan trọng nhất. Với nhận diện ký tự (OCR), ta không được biến đổi quá mạnh.
datagen = ImageDataGenerator(
    rotation_range=10,      # Xoay ngẫu nhiên +/- 10 độ (biển số xe thường không nghiêng quá nhiều)
    width_shift_range=0.1,  # Dịch chuyển sang trái/phải tối đa 10% chiều rộng
    height_shift_range=0.1, # Dịch chuyển lên/xuống tối đa 10% chiều cao
    shear_range=0.1,        # Làm méo ảnh (giống như nhìn nghiêng)
    zoom_range=0.1,         # Phóng to/thu nhỏ ngẫu nhiên 10%
    fill_mode='nearest',    # Lấp đầy các khoảng trống sinh ra khi xoay bằng pixel gần nhất
    horizontal_flip=False,  # QUAN TRỌNG: Không lật ngược ảnh (số 8 lật thì ok, nhưng chữ B lật sẽ sai)
    vertical_flip=False     # Không lật dọc
)

def augment_image(image_path, output_folder, num_augments=20):
    """
    Hàm sinh dữ liệu từ 1 ảnh gốc
    :param image_path: Đường dẫn ảnh gốc (ví dụ: 'raw_data/8/img1.jpg')
    :param output_folder: Thư mục lưu ảnh mới
    :param num_augments: Số lượng ảnh muốn sinh ra từ 1 ảnh gốc
    """
    
    # Tạo thư mục lưu nếu chưa có
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Đọc ảnh và chuyển đổi sang mảng numpy
    try:
        img = load_img(image_path, color_mode='grayscale') # Đọc ảnh xám cho nhẹ, hoặc bỏ tham số này nếu muốn ảnh màu
        x = img_to_array(img)  # Chuyển thành mảng (height, width, 1)
        x = x.reshape((1,) + x.shape)  # Reshape thành (1, height, width, 1) - chuẩn input của Keras
    except Exception as e:
        print(f"Lỗi đọc file {image_path}: {e}")
        return

    # Sinh ảnh
    i = 0
    # .flow() sẽ tự động sinh ảnh ngẫu nhiên vô hạn, ta cần vòng lặp để dừng lại
    for batch in datagen.flow(x, batch_size=1, 
                              save_to_dir=output_folder, 
                              save_prefix='aug', 
                              save_format='jpg'):
        i += 1
        if i >= num_augments:
            break  # Dừng khi đủ số lượng

    print(f"Đã sinh {num_augments} ảnh mới tại: {output_folder}")

# --- CÁCH SỬ DỤNG ---

# Giả sử bạn có ảnh gốc tên là '46880_1.jpg' (số 😎
input_img = './data_thu_nghiem/chaar_11.jpg' 
output_dir = './training/train_data1/70' # Thư mục sẽ chứa các biến thể của số 8

augment_image(input_img, output_dir, num_augments=30)