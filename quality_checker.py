import cv2
import numpy as np

MIN_RECOMMENDED_HEIGHT = 20.0

def estimate_character_height(image):
    """
    Estimates text character height in pixels using OpenCV.
    
    Uses Contrast Limited Adaptive Histogram Equalization (CLAHE) and dual-polarity
    Otsu binarization to extract candidate text connected components, filtering by
    natural character aspect ratio and area solidity.
    
    Returns:
        tuple: (estimated_height, message, warning, is_suitable)
            - estimated_height: float or None (in pixels, measured before any resizing)
            - message: str (quality description message)
            - warning: bool (whether a warning should be displayed)
            - is_suitable: bool (always True for processing, never blocks OCR)
    """
    if image is None:
        return None, "Invalid image format or corrupted image.", True, False
        
    h_img, w_img = image.shape[:2]
    if h_img < 10 or w_img < 10:
        return None, "Image dimensions are too small for OCR processing.", True, False

    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Apply CLAHE to balance lighting and local contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Evaluate both polarities (dark text on light background vs light on dark)
    _, thresh_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, thresh_norm = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Pick polarity with reasonable foreground text coverage ratio (1% to 45%)
    r_inv = np.count_nonzero(thresh_inv) / float(h_img * w_img)
    r_norm = np.count_nonzero(thresh_norm) / float(h_img * w_img)

    chosen_thresh = thresh_inv if r_inv < r_norm else thresh_norm

    # Connected Components with Stats
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(chosen_thresh, connectivity=8)

    valid_heights = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]

        # Ignore extreme noise or page-spanning components
        if h < 4 or w < 2:
            continue
        if h > 0.85 * h_img or w > 0.9 * w_img:
            continue

        aspect_ratio = w / float(h)
        # Typical character aspect ratio range
        if 0.1 <= aspect_ratio <= 3.5:
            fill_extent = area / float(w * h)
            # Characters have strokes and white space, avoiding solid blocks
            if 0.1 <= fill_extent <= 0.92:
                valid_heights.append(h)

    # Fallback to adaptive thresholding if Otsu found very few candidates
    if len(valid_heights) < 3:
        adapt_thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        num_labels_a, _, stats_a, _ = cv2.connectedComponentsWithStats(adapt_thresh, connectivity=8)
        for i in range(1, num_labels_a):
            x, y, w, h, area = stats_a[i]
            if h < 4 or w < 2 or h > 0.85 * h_img or w > 0.9 * w_img:
                continue
            aspect_ratio = w / float(h)
            if 0.1 <= aspect_ratio <= 3.5:
                fill_extent = area / float(w * h)
                if 0.1 <= fill_extent <= 0.92:
                    valid_heights.append(h)

    # If reliable candidate character heights exist (at least 2 candidates)
    if len(valid_heights) >= 2:
        median_height = round(float(np.median(valid_heights)), 1)
        
        if median_height < MIN_RECOMMENDED_HEIGHT:
            return (
                median_height,
                "Text is too small. Please crop the image or upload a clearer, higher-resolution image.",
                True,
                True
            )
        else:
            return (
                median_height,
                "Image quality is suitable for OCR processing.",
                False,
                True
            )
    else:
        # Fallback for very tight crops: text typically spans ~45%-60% of crop height
        if h_img <= 45:
            est_h = round(h_img * 0.5, 1)
            return (
                est_h,
                "Text is too small. Please crop the image or upload a clearer, higher-resolution image.",
                True,
                True
            )
        return (
            None,
            "Unable to estimate text size. You can still proceed with processing.",
            False,
            True
        )

def get_upscale_factor(image, original_text_height=None):
    """
    Selects internal upscaling factor (1x, 2x, or 3x) based on the measured
    original text size and crop dimensions.
    """
    if image is None:
        return 1
        
    h_img, w_img = image.shape[:2]
    
    # 1. Selection based on measured original text height
    if original_text_height is not None:
        if original_text_height < 12.0:
            return 3  # Very small font (e.g. 7-11px -> 21-33px)
        elif original_text_height < MIN_RECOMMENDED_HEIGHT:
            return 2  # Moderately small font (e.g. 12-19px -> 24-38px)
        else:
            return 1  # Standard font >= 20px, no scaling required
            
    # 2. Selection based on crop dimensions if text height could not be isolated
    if h_img < 80 or (h_img < 100 and w_img < 600):
        return 3
    elif h_img < 160 or (h_img < 200 and w_img < 1000):
        return 2
    else:
        return 1

def upscale_and_enhance(image, factor):
    """
    Upscales image using INTER_CUBIC interpolation, applying CLAHE contrast
    enhancement and Gaussian noise reduction to optimize character detection.
    
    Parameters:
        image (numpy.ndarray): Input image before upscaling.
        factor (int): Upscaling factor (1, 2, or 3).
        
    Returns:
        numpy.ndarray: Upscaled and enhanced image.
    """
    if factor <= 1 or image is None:
        return image
        
    h, w = image.shape[:2]
    new_w, new_h = int(w * factor), int(h * factor)
    
    # INTER_CUBIC interpolation provides smooth character edges without jagged pixelation
    upscaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Contrast enhancement (CLAHE on luminance channel)
    if len(upscaled.shape) == 3:
        yuv = cv2.cvtColor(upscaled, cv2.COLOR_BGR2YUV)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        enhanced = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(upscaled)
        
    # Light noise reduction to smooth bicubic interpolation ringing
    enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0.5)
    return enhanced

def check_image_quality_and_upscale(image):
    """
    Comprehensive quality check and auto-upscale planner:
    - Calculates actual image/crop dimensions.
    - Measures approximate original text-region height before resizing.
    - Determines 1x, 2x, or 3x upscaling factor.
    - Preserves original measurements separately from enlarged pixel values.
    
    Returns:
        dict: Quality metrics, original & processed dimensions, and upscaling parameters.
    """
    if image is None:
        return {
            "status": "error",
            "error": "Invalid or corrupted image format."
        }
        
    h_img, w_img = image.shape[:2]
    orig_dim = [int(w_img), int(h_img)]
    
    # 1. Measure approximate original text height before any resizing
    orig_h, base_msg, warn, is_suitable = estimate_character_height(image)
    
    # 2. Select suitable upscaling factor (1x, 2x, 3x)
    factor = get_upscale_factor(image, orig_h)
    
    proc_dim = [int(w_img * factor), int(h_img * factor)]
    enlarged_h = round(orig_h * factor, 1) if orig_h is not None else None
    
    # 3. Formulate message describing original measurements and upscaling action
    if factor > 1:
        if orig_h is not None:
            message = (
                f"Original text is small ({orig_h} px). "
                f"Automatically applied {factor}× OpenCV upscaling "
                f"({orig_dim[0]}×{orig_dim[1]} → {proc_dim[0]}×{proc_dim[1]} px) "
                f"with contrast enhancement for optimal OCR."
            )
        else:
            message = (
                f"Small crop dimensions ({orig_dim[0]}×{orig_dim[1]} px). "
                f"Automatically applied {factor}× OpenCV upscaling "
                f"({proc_dim[0]}×{proc_dim[1]} px) "
                f"with contrast enhancement for optimal OCR."
            )
        warning = True  # Original text is small (per requirement 9: do not use enlarged height as proof of good quality)
    else:
        message = base_msg
        warning = warn

    return {
        "status": "success",
        "estimated_height": orig_h,
        "original_text_height": orig_h,
        "enlarged_text_height": enlarged_h,
        "original_dimensions": orig_dim,
        "processed_dimensions": proc_dim,
        "upscale_factor": factor,
        "min_recommended_height": int(MIN_RECOMMENDED_HEIGHT),
        "message": message,
        "warning": warning,
        "is_suitable": True,  # Never block OCR processing
        "image_width": orig_dim[0],
        "image_height": orig_dim[1]
    }
