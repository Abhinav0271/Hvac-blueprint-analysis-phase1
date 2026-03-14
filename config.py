"""
config.py — Configuration settings for the HVAC pipeline.
"""

# Google Vision API key for OCR (title block reading, schedule extraction)
GOOGLE_VISION_API_KEY = "AIzaSyB6tLSxyIdJpaIrD9YqZ_RapKc2IlBXc28"

# Path to trained YOLOv8 model weights
YOLO_MODEL_PATH = "yolo/weights/best.pt"

# YOLO inference settings
YOLO_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 1280
YOLO_IOU_THRESHOLD = 0.3

# Content cropping DPI (must match YOLO training tile resolution)
CONTENT_CROP_DPI = 400
