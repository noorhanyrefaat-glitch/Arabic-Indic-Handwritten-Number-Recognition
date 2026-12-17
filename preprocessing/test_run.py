import cv2
from digit_segmentation import segment_multi_digit_number

thresh, vis, digits = segment_multi_digit_number(r"..\additional_data\raw\digit_0.jpg")
cv2.imwrite("result_boxes.png", vis)
print("عدد الأجزاء اللي اتفصلت:", len(digits))
