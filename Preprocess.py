import numpy as np
import cv2

def gray_scale(image: np.ndarray):
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image # Trả về ảnh nếu đã là grayscale

def enchance_contrast(image: np.ndarray, kernel_size: int = 3):
    # Sử dụng top hat và black hat để tăng cường tương phản, giúp làm nổi bật ký tự
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    top_hat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
    black_hat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)
    image = cv2.add(image, top_hat)
    image = cv2.subtract(image, black_hat)
    return image

def thresholding(image: np.ndarray):
    """
    Sử dụng Ngưỡng Thích ứng (Adaptive Thresholding) thay vì ngưỡng cố định.
    Giúp xử lý ảnh biển số bị mờ và ánh sáng không đồng đều tốt hơn.
    """
    # 🌟 Bổ sung 1: Làm mờ Gaussian để giảm nhiễu trước khi nhị phân hóa
    image = cv2.GaussianBlur(image, (5, 5), 0)
    
    # 🌟 Bổ sung 2: Adaptive Thresholding
    # Tham số: Block Size=21, C=4. Có thể điều chỉnh 
    binary_img = cv2.adaptiveThreshold(
        image, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 
        15,   # Kích thước vùng lân cận (phải là số lẻ)
        5     # Hằng số trừ đi từ trung bình (điều chỉnh độ nhạy)
    )

    # 🌟 Bổ sung 3: Morphology Close để lấp đầy các khoảng trống nhỏ (chống đứt nét)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary_img = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)
    
    return binary_img

def morp_open(image: np.ndarray, kernel_size: int = 3):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

def morp_close(image: np.ndarray, kernel_size: int = 3):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)