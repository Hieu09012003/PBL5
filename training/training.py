import os
import glob
import cv2
import numpy as np
import sys

# --- Cấu hình ---
digit_w, digit_h = 30, 60

# Tự động xác định đường dẫn `train_data` nằm cùng thư mục với file .py
script_dir = os.path.dirname(os.path.abspath(__file__))
digit_path = os.path.join(script_dir, "train_data1")
out_model = os.path.join(script_dir, "svm.xml")

# Các phần mở rộng ảnh được hỗ trợ
image_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")

def collect_samples(path):
    print("Dataset absolute path:", path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset path not found: {path}")

    subdirs = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))])
    print("Found subdirs:", subdirs)
    samples = []
    labels = []

    for sub in subdirs:
        subpath = os.path.join(path, sub)

        # Gán nhãn
        lbl = None
        if sub.isdigit():
            lbl = int(sub)
        elif len(sub) == 1 and sub.isalpha():
            lbl = ord(sub.upper())
        else:
            try:
                lbl = int(sub)
            except:
                print(f"  Skip folder (cannot parse label): {sub}")
                continue

        # Lấy danh sách ảnh
        files = []
        for patt in image_exts:
            files.extend(glob.glob(os.path.join(subpath, patt)))
        files = sorted(files)

        if not files:
            print(f"  No images in folder: {subpath}")
            continue

        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print("   Cannot read image (skipped):", f)
                continue

            img = cv2.resize(img, (digit_w, digit_h))
            sample = (img.reshape(1, -1).astype(np.float32)) 
            samples.append(sample)
            labels.append(lbl)

    if len(samples) == 0:
        print("\n--- Diagnostics ---")
        print("cwd:", os.getcwd())
        print("train_data exists:", os.path.exists(path))
        print("subdirs:", subdirs)
        raise RuntimeError("No training samples collected. Fix dataset path / structure.")

    X = np.vstack(samples)
    y = np.array(labels, dtype=np.int32).reshape(-1, 1)
    print(f"Collected samples: {X.shape}, labels: {y.shape}")
    return X, y

def train_and_save():
    X, y = collect_samples(digit_path)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 1000, 1e-6))

    print("Training SVM ...")
    svm.train(X, cv2.ml.ROW_SAMPLE, y)
    svm.save(out_model)
    print("✅ Saved model to", out_model)

    # Test thử dự đoán một mẫu
    ret, res = svm.predict(X[0].reshape(1, -1))
    print("Example predict:", int(res[0, 0]), "ground-truth:", int(y[0, 0]))

if __name__ == "__main__":
    try:
        train_and_save()
    except Exception as e:
        print("❌ ERROR:", e)
        sys.exit(1)
