import cv2
import numpy as np
import math

def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Xoay ảnh theo góc (đơn vị độ), giữ nguyên kích thước ảnh.
    """
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,  # nội suy mượt hơn INTER_LINEAR
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def compute_skew(image: np.ndarray) -> float:
    """
    Tính góc nghiêng của biển số xe (âm: nghiêng trái, dương: nghiêng phải)
    Dùng HoughLinesP để ổn định hơn HoughLines gốc.
    """
    # Chuyển sang grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Làm mượt & tăng cạnh
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Hough Line Probabilistic — ổn định hơn với ảnh thực tế
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=30, maxLineGap=10)
    if lines is None or len(lines) == 0:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        # chỉ lấy góc hợp lý (đường gần ngang)
        if -45 < angle < 45:
            angles.append(angle)

    if len(angles) == 0:
        return 0.0

    # Dùng median để loại bỏ nhiễu
    median_angle = np.median(angles)
    return median_angle


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Hiệu chỉnh góc nghiêng ảnh biển số tự động.
    """
    angle = compute_skew(image)
    if abs(angle) > 0.5:  # bỏ qua nghiêng rất nhỏ
        rotated = rotate_image(image, -angle)
        return rotated
    return image


def enhance(image: np.ndarray) -> np.ndarray:
    """
    Tăng cường ảnh: tăng tương phản + sharpen + nhấn ký tự.
    """
    # Chuyển xám nếu cần
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # CLAHE (tăng tương phản cục bộ)
 # Chuyển xám nếu cần
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 💥 THAY ĐỔI: CLAHE (tăng tương phản cục bộ)
    # Tăng clipLimit từ 2.5 lên 3.0 để tăng cường tương phản mạnh hơn
    # cho các vùng tối/sáng cục bộ, giúp ký tự nổi bật hơn.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)) 
    enhanced = clahe.apply(gray)

    # Làm sắc nét (sharpen filter) (Giữ nguyên)
    kernel_sharpen = np.array([[0, -1, 0],
                               [-1, 5, -1],
                               [0, -1, 0]])
    enhanced = cv2.filter2D(enhanced, -1, kernel_sharpen)

    # Dùng top-hat & black-hat để nhấn mạnh nét ký tự (Giữ nguyên)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)
    enhanced = cv2.add(enhanced, tophat)
    enhanced = cv2.subtract(enhanced, blackhat)

    return enhanced
