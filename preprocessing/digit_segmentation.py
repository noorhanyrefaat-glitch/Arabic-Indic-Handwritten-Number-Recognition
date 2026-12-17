import cv2
import numpy as np

def segment_multi_digit_number(image_path, target_size=(28, 28), pad=4, min_area=20, min_h=5, border_crop=15):
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"مش عارف يقرأ الصورة من المسار ده: {image_path}")

    # قص حواف السكانر الغامقة لو الصورة كبيرة
    h_img, w_img = gray.shape
    if border_crop > 0 and h_img > 2 * border_crop and w_img > 2 * border_crop:
        gray = gray[border_crop:h_img - border_crop, border_crop:w_img - border_crop]

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if (w * h >= min_area) and (h >= min_h):
            boxes.append((x, y, w, h))

    # ترتيب الخانات من الشمال لليمين
    boxes.sort(key=lambda b: b[0])

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    digits = []

    for x, y, w, h in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        crop = thresh[y:y + h, x:x + w]

        side = max(w, h) + 2 * pad
        sq = np.zeros((side, side), dtype=np.uint8)
        sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = crop

        digits.append(cv2.resize(sq, target_size))

    return thresh, vis, digits
def prepare_digits_for_model(digits, layout="NCHW", normalize=True):
    """يحوّل قائمة الأرقام (28, 28) إلى مصفوفة جاهزة لإدخالها على الموديل."""
    if not digits:
        empty_shape = (0, 1, 28, 28) if layout.upper() == "NCHW" else (0, 28, 28, 1)
        return np.empty(empty_shape, dtype=np.float32)

    arr = np.stack(digits, axis=0)  # (N, H, W)
    if normalize:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)

    layout = layout.upper()
    if layout == "NCHW":
        return np.expand_dims(arr, axis=1)  # (N, 1, H, W)
    elif layout == "NHWC":
        return np.expand_dims(arr, axis=-1)  # (N, H, W, 1)
    else:
        raise ValueError("layout لازم يكون 'NCHW' أو 'NHWC'")
