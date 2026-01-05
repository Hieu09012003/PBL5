import cv2
import numpy as np

# Giữ nguyên class Contour nếu bạn sử dụng nó để đóng gói dữ liệu
class Contour:
    def __init__(self, contour_data, numeric: bool = False):
        self.contour_data = contour_data
        self.is_numeric = numeric

    def get_contour(self) -> tuple:
        return self.contour_data

    def get_is_numeric(self) -> bool:
        return self.is_numeric

    def __str__(self) -> str:
        return f"Contour: {self.contour_data}, Numeric: {self.is_numeric}"

    # ... giữ nguyên các staticmethod khác ...


def find_and_split_characters(binary_img, img_width=120, img_height=200):
    """
    Tìm contour, lọc ký tự hợp lệ và phân chia thành 2 dòng (cho biển số xe máy).
    Đã tinh chỉnh logic lọc để chống lại lỗi mất ký tự do mờ/hỏng.
    
    :param binary_img: Ảnh nhị phân đã tiền xử lý.
    :param img_width, img_height: Kích thước chuẩn hóa của biển số (dùng để lọc)
    :return: Danh sách các bounding box (x, y, w, h) của ký tự dòng 1 và dòng 2 (đã sắp xếp).
    """
    if binary_img is None or binary_img.size == 0:
        return [], []

    # 1. Tìm tất cả các contour
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return [], []
        
    valid_contours = []
    
    lp_h, lp_w = binary_img.shape[:2]
    lp_area = lp_h * lp_w # Tính tổng diện tích biển số
    
    # 2. Lọc Contour Hợp lệ (Đã tinh chỉnh các giới hạn lọc)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cnt_area = w * h
        
        # Tỷ lệ Chiều cao
        h_ratio = h / lp_h
        # 💥 ĐÃ SỬA: Nới lỏng min height ratio từ 0.30 xuống 0.25 để bắt ký tự bị mờ
        is_valid_height = (h_ratio > 0.25 and h_ratio < 0.75) 
        
        # Tỷ lệ Diện tích
        min_area_ratio = 0.005 # 0.5% diện tích biển số. Điều chỉnh nếu cần.
        is_too_small = (cnt_area < min_area_ratio * lp_area)

        # Aspect Ratio
        w_h_ratio = w / h 
        is_valid_aspect = (w_h_ratio > 0.1 and w_h_ratio < 1.0) 
        
        # Nếu là đường viền lớn bất thường thì loại bỏ
        is_too_large = (w > 0.9 * lp_w) or (h > 0.9 * lp_h) 

        # 💥 ĐÃ SỬA: Bổ sung tiêu chí lọc is_too_small
        if is_valid_height and is_valid_aspect and not is_too_large and not is_too_small:
            # Lưu trữ: (x, y, w, h)
            valid_contours.append((x, y, w, h))

    if not valid_contours:
        return [], []
        
    # 3. Tách dòng biển số (Xử lý biển số hai dòng)
    # Sắp xếp theo Y để tìm điểm phân cách
    valid_contours.sort(key=lambda item: item[1]) 

    y_coords = [item[1] + item[3] // 2 for item in valid_contours] # Dùng Y_center
    median_y = np.median(y_coords)

    line1_contours = []
    line2_contours = []

    for contour in valid_contours:
        x, y, w, h = contour
        # Phân loại dựa trên đường phân cách Y
        if y + h // 2 < median_y:
            line1_contours.append(contour)
        else:
            line2_contours.append(contour)
            
    # 4. Sắp xếp các ký tự độc lập theo tọa độ X
    line1_contours.sort(key=lambda item: item[0])
    line2_contours.sort(key=lambda item: item[0])

    return line1_contours, line2_contours