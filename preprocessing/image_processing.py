"""معالجة الصورة: الخطوات 1 إلى 4 (استقبال، Grayscale، Thresholding، إزالة التشويش)."""
import cv2
import numpy as np

MAX_SIDE = 1600  # الصور الأكبر من كده بنصغرها


def load_image(source):
    """1) استقبال الصورة: مسار (يدعم العربي على ويندوز) أو مصفوفة NumPy."""
    if isinstance(source, np.ndarray):
        img = source
    else:
        data = np.fromfile(str(source), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            raise ValueError(f"مش قادر أقرأ الصورة: {source}")
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def to_grayscale(img):
    """2) تحويل لتدرج الرمادي."""
    if img.ndim == 2:
        return img.copy()
    code = cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(img, code)


def binarize(gray):
    """3) فصل الكتابة عن الخلفية. الناتج: الكتابة أبيض والخلفية أسود."""
    smooth = cv2.medianBlur(gray, 3)
    # تقدير الخلفية وقسمتها لإلغاء الظل والإضاءة غير المتساوية
    k = max(31, min(gray.shape) // 15) | 1
    background = cv2.morphologyEx(
        smooth, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flat = cv2.divide(smooth, background, scale=255)
    otsu, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # عتبتين (Hysteresis): الخط الباهت يتقبل بس لو متوصل بخط واضح،
    # وده بيمنع تقطيع الرقم من غير ما ملمس الورق يتحسب كتابة
    strong = flat < min(otsu, 225)
    weak = (flat < min(otsu + 20, 238)).astype(np.uint8)
    _, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(labels[strong & (weak > 0)])
    return (np.isin(labels, keep) & (weak > 0)).astype(np.uint8) * 255


def remove_noise(binary, min_rel_size=0.12, min_area=12):
    """4) إزالة التشويش بحجم نسبي، مع الحفاظ على نقطة الصفر (٠)."""
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    clean = np.zeros_like(closed)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not ids:
        return clean

    size = {i: max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) for i in ids}
    # الحجم المرجعي: وسيط الأحجام موزون بكمية الحبر (ثابت قدام النقط الصغيرة)
    H, W = closed.shape
    touches = {i: stats[i, 0] <= 1 or stats[i, 1] <= 1 or stats[i, 0] + stats[i, 2] >= W - 1
               or stats[i, 1] + stats[i, 3] >= H - 1 for i in ids}
    # أي حاجة لامسة الحافة (ظل أو طرف ورقة) متدخلش في الحجم المرجعي
    ordered = sorted([i for i in ids if not touches[i]] or ids, key=size.get)
    ink = np.cumsum([stats[i, cv2.CC_STAT_AREA] for i in ordered])
    ref = size[ordered[int(np.searchsorted(ink, ink[-1] / 2))]]

    for i in ids:
        if size[i] < min_rel_size * ref:
            continue
        # على الحافة: قصاصة صغيرة أو ظل/طرف ورقة كبير جداً
        if touches[i] and (size[i] < 0.5 * ref or size[i] > 4 * ref):
            continue
        clean[labels == i] = 255
    return clean


def preprocess(source):
    gray = to_grayscale(load_image(source))
    binary = binarize(gray)
    return {"gray": gray, "binary": binary, "clean": remove_noise(binary)}
