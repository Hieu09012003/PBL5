from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import numpy as np
import os
import glob # Thư viện giúp tìm file nhanh

# 1. Cấu hình Augmentation (Giữ nguyên như của bạn)
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    fill_mode='nearest',
    horizontal_flip=False,
    vertical_flip=False
)

def augment_folder(input_folder, output_folder, num_augments_per_img=20):
    """
    Sinh dữ liệu cho toàn bộ ảnh trong thư mục input
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Lấy danh sách tất cả các file jpg, png trong thư mục
    list_images = glob.glob(os.path.join(input_folder, "*.[jJ][pP]*")) # Bắt cả .jpg, .jpeg, .png...
    
    print(f"Tìm thấy {len(list_images)} ảnh gốc trong {input_folder}")

    for img_path in list_images:
        try:
            # Lấy tên file gốc để đặt tên cho file mới (ví dụ: img1.jpg -> aug_img1_0.jpg)
            filename = os.path.basename(img_path).split('.')[0]
            
            # Load và xử lý ảnh
            img = load_img(img_path, color_mode='grayscale') 
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape)

            # Sinh ảnh
            i = 0
            for batch in datagen.flow(x, batch_size=1, 
                                      save_to_dir=output_folder, 
                                      save_prefix=f"aug_{filename}", 
                                      save_format='jpg'):
                i += 1
                if i >= num_augments_per_img:
                    break
            
            print(f"-> Đã xong ảnh: {filename}")
            
        except Exception as e:
            print(f"Lỗi khi xử lý file {img_path}: {e}")

    print("--- HOÀN TẤT ---")

# --- SỬ DỤNG ---
# Input: Thư mục chứa ảnh gốc của số 8
input_dir = 'data_thu_nghiem' 

# Output: Thư mục chứa dữ liệu đã làm giàu
output_dir = 'dataset_augmented'

# Chạy hàm (Nhớ tạo thư mục raw_data/8 và bỏ vài ảnh vào trước khi chạy)
# augment_folder(input_dir, output_dir, num_augments_per_img=10)