import numpy as np
from preprocessing.digit_segmentation import (
    prepare_digits_for_model,
    segment_multi_digit_number,
)


def test_segmentation_and_preparation():
    img_path = r"additional_data\raw\digit_0.jpg"
    thresh, vis, digits = segment_multi_digit_number(img_path)

    assert thresh is not None and thresh.ndim == 2
    assert vis is not None and vis.ndim == 3
    assert isinstance(digits, list) and len(digits) > 0

    for d in digits:
        assert d.shape == (28, 28)
        assert d.dtype == np.uint8

    batch_nchw = prepare_digits_for_model(digits, layout="NCHW", normalize=True)
    assert batch_nchw.shape == (len(digits), 1, 28, 28)
    assert batch_nchw.dtype == np.float32
    assert 0.0 <= float(batch_nchw.min()) and float(batch_nchw.max()) <= 1.0

    batch_nhwc = prepare_digits_for_model(digits, layout="NHWC", normalize=True)
    assert batch_nhwc.shape == (len(digits), 28, 28, 1)

    empty_batch = prepare_digits_for_model([], layout="NCHW", normalize=True)
    assert empty_batch.shape == (0, 1, 28, 28)

    print(
        f"OK -> digits: {len(digits)}, "
        f"NCHW: {batch_nchw.shape}, "
        f"NHWC: {batch_nhwc.shape}, "
        f"range: [{batch_nchw.min():.1f}, {batch_nchw.max():.1f}]"
    )


if __name__ == "__main__":
    test_segmentation_and_preparation()
