import cv2
import os
import numpy as np

def manual_segmentation(image_path, output_folder):
    # 1. Đọc ảnh
    img = cv2.imread(image_path)
    if img is None:
        print("Không đọc được ảnh!")
        return

    # 2. CHỌN VÙNG BIỂN SỐ BẰNG TAY (QUAN TRỌNG)
    print("Hãy dùng chuột quét vùng biển số, sau đó nhấn ENTER. Nhấn C để hủy.")
    r = cv2.selectROI("Chon Bien So", img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("Chon Bien So")
    
    # Nếu người dùng nhấn C (cancel) thì r sẽ toàn 0
    if r[2] == 0 or r[3] == 0:
        print("Đã hủy chọn.")
        return

    # Cắt vùng biển số ra (Crop)
    # r = (x, y, w, h)
    plate_img = img[int(r[1]):int(r[1]+r[3]), int(r[0]):int(r[0]+r[2])]
    
    # --- BẮT ĐẦU XỬ LÝ TRÊN ẢNH ĐÃ CẮT ---
    
    # Chuyển xám và làm mờ nhẹ để bớt nhiễu (do ảnh của bạn hơi mờ)
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Nhị phân hóa
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)

    # Tìm contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    count = 0
    plate_h, plate_w = binary.shape # Kích thước của riêng cái biển số
    
    # Sắp xếp contour từ trái qua phải, từ trên xuống dưới để lưu đúng thứ tự (tương đối)
    # Bước này giúp bạn dễ quản lý file hơn
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    # Sắp xếp dựa trên toạ độ Y (dòng) trước, rồi đến X (cột) sau thì phức tạp hơn, 
    # ở đây ta cứ duyệt bình thường lọc nhiễu trước.

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        
        # --- BỘ LỌC MỚI (DÀNH CHO BIỂN 2 DÒNG) ---
        
        # 1. Chiều cao: Với biển vuông 2 dòng, ký tự chiếm khoảng 20% - 50% chiều cao biển
        # Ta hạ ngưỡng min xuống 0.2 (20%) thay vì 0.4
        if h > plate_h * 0.2 and h < plate_h * 0.6:
            
            # 2. Tỷ lệ khung hình (Aspect Ratio)
            aspect_ratio = w / float(h)
            
            # 3. Diện tích: Loại bỏ các chấm nhiễu quá nhỏ
            area = w * h
            if area > 50 and 0.15 < aspect_ratio < 0.9:
                
                # Cắt ký tự
                char_crop = binary[y:y+h, x:x+w]
                
                # Thêm viền đen (Padding) để khi train model không bị mất nét
                char_crop = cv2.copyMakeBorder(char_crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
                
                # Resize chuẩn
                char_crop = cv2.resize(char_crop, (30, 60))
                
                # Lưu
                file_name = os.path.join(output_folder, f"chaar_{count}.jpg")
                cv2.imwrite(file_name, char_crop)
                count += 1
                
                # Vẽ hình chữ nhật lên ảnh gốc để bạn kiểm tra xem code bắt đúng không
                cv2.rectangle(plate_img, (x,y), (x+w, y+h), (0, 255, 0), 1)

    # Hiển thị kết quả kiểm tra
    cv2.imshow("Ket qua cat", plate_img)
    print(f"Đã cắt được {count} ký tự vào thư mục '{output_folder}'. Nhấn phím bất kỳ để thoát.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- CHẠY THỬ ---
manual_segmentation('590042991_1574349313563875_1265302761917020563_n (1).jpg', 'data_thu_nghiem')