"""فصل الأرقام: الخطوات 5 إلى 9."""
import cv2
import numpy as np

from image_processing import preprocess


def find_boxes(clean):
    """5) اكتشاف حدود الأرقام، مع ضم أجزاء الرقم المقطوع."""
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [list(cv2.boundingRect(c)) for c in contours]
    if not boxes:
        return []
    ref_h = np.percentile([b[3] for b in boxes], 75)

    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                x_overlap = min(ax + aw, bx + bw) - max(ax, bx)
                y_gap = max(ay, by) - min(ay + ah, by + bh)
                if x_overlap > 0.5 * min(aw, bw) and y_gap < 0.25 * ref_h:
                    x, y = min(ax, bx), min(ay, by)
                    boxes[i] = [x, y, max(ax + aw, bx + bw) - x, max(ay + ah, by + bh) - y]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def sort_left_to_right(boxes):
    """7) الأعداد العربية بتتكتب من الشمال لليمين (سطر واحد)."""
    return sorted(boxes, key=lambda b: b[0] + b[2] / 2)


def normalize_digit(crop, size=28, inner=20):
    """8) تصغير مع الحفاظ على النسبة (أطول ضلع = inner) ثم توسيط وPadding."""
    h, w = crop.shape
    s = inner / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    small = cv2.resize(crop, (nw, nh), interpolation=interp)
    canvas = np.zeros((size, size), np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    return canvas


def segment_multi_digit_number(source):
    """يرجع (الصورة الثنائية النظيفة، صورة بالمربعات، قائمة الأرقام 28×28)."""
    stages = preprocess(source)
    clean = stages["clean"]
    boxes = sort_left_to_right(find_boxes(clean))

    vis = cv2.cvtColor(stages["gray"], cv2.COLOR_GRAY2BGR)
    digits = []
    for n, (x, y, w, h) in enumerate(boxes, 1):
        # 6) كل رقم في صورة مستقلة
        digits.append(normalize_digit(clean[y:y + h, x:x + w]))
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(vis, str(n), (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return clean, vis, digits


def prepare_digits_for_model(digits, layout="NCHW"):
    """9) مصفوفة float32 بقيم من 0 إلى 1: ‏(N,1,28,28) أو (N,28,28,1)."""
    layout = layout.upper()
    if layout not in ("NCHW", "NHWC"):
        raise ValueError("layout لازم يكون 'NCHW' أو 'NHWC'")
    arr = np.asarray(digits, np.float32).reshape(-1, 28, 28) / 255.0
    return arr[:, None] if layout == "NCHW" else arr[..., None]
