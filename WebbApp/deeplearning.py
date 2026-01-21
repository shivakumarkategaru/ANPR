import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pytesseract as pt
import shutil
import shutil

# Set dynamic base path
BASE_PATH = os.path.dirname(os.path.abspath(__file__))

# Define paths
YOLO_MODEL_PATH = os.path.join(BASE_PATH, 'models', 'yolov5s.pt') 
HAAR_CASCADE_PATH = os.path.join(cv2.data.haarcascades, 'haarcascade_russian_plate_number.xml')
PREDICT_DIR = os.path.join(BASE_PATH, 'static', 'predict')
ROI_DIR = os.path.join(BASE_PATH, 'static', 'roi')

# Ensure directories exist
os.makedirs(PREDICT_DIR, exist_ok=True)
os.makedirs(ROI_DIR, exist_ok=True)

# Tesseract Configuration
# Attempt to find Tesseract on common Windows paths
tesseract_paths = [
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
    r'C:\Users\jeeva\AppData\Local\Programs\Tesseract-OCR\tesseract.exe',
    os.getenv('TESSERACT_CMD', '')
]
for path in tesseract_paths:
    if os.path.exists(path):
        pt.pytesseract.tesseract_cmd = path
        print(f"Tesseract found at: {path}")
        break

# YOLO Loader
yolo_model = None
try:
    from ultralytics import YOLO
    print("Loading standard YOLOv5s model...")
    # Use standard model name; Ultralytics will auto-download/cache the correct version
    # This avoids "models.yolo" dependency errors with old local files
    yolo_model = YOLO('yolov5s.pt') 
    print("YOLOv5s model loaded successfully.")
except ImportError:
    print("Ultralytics not installed or import failed. Skipping YOLO integration.")
except Exception as e:
    print(f"Error loading YOLO model: {e}. Using Haar Cascade fallback only.")


def detect_plate_contours(image):
    # Contour-based detection for tighter fit
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Bilateral filter removes noise while keeping edges sharp
    bfilter = cv2.bilateralFilter(gray, 11, 17, 17) 
    edged = cv2.Canny(bfilter, 30, 200) 
    
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]
    
    location = None
    for contour in contours:
        # Approx polygon
        approx = cv2.approxPolyDP(contour, 10, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / float(h)
            
            # Typical license plate area and aspect ratio check
            if 2.5 < aspect_ratio < 7 and (w*h) > 500:
                location = approx
                return (x, y, x + w, y + h)
    return None

def object_detection(path, filename):
    image = cv2.imread(path)
    if image is None:
        print(f"Error: Could not read image at {path}")
        return None
        
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # For YOLO
    
    vehicle_roi = None
    vehicle_coords = None

    # Step 1: Detect Vehicle using YOLO (if available)
    if yolo_model:
        try:
            results = yolo_model(image_rgb, verbose=False)
            vehicle_classes = [2, 3, 5, 7] # Car, Bike, Bus, Truck
            
            best_box = None
            max_area = 0

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    print(f"DEBUG: YOLO Class={cls} Conf={conf:.2f}")
                    
                    if cls in vehicle_classes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        area = (x2 - x1) * (y2 - y1)
                        if area > max_area:
                            max_area = area
                            best_box = (x1, y1, x2, y2)
            
            if best_box:
                x1, y1, x2, y2 = best_box
                vehicle_roi = image[y1:y2, x1:x2]
                vehicle_coords = (x1, y1, x2, y2)
                print(f"Vehicle detected: {best_box}")
            else:
                print("No vehicle detected by YOLO. Using full image.")

        except Exception as e:
            print(f"YOLO inference failed: {e}")

    # Determine Target Image for Plate Detection
    target_img = vehicle_roi if vehicle_roi is not None else image
    
    # METHOD 1: Contour Detection (Often tighter/better)
    print("Attempting Contour Detection...")
    contour_rect = detect_plate_contours(target_img)
    
    final_coords = None
    
    if contour_rect:
        px, py, px2, py2 = contour_rect
        pw, ph = px2 - px, py2 - py
        print(f"Plate found via Contours: {contour_rect}")
        
         # Map back to original image coordinates
        if vehicle_coords:
            vx1, vy1, vx2, vy2 = vehicle_coords
            real_x = vx1 + px
            real_y = vy1 + py
        else:
            real_x, real_y = px, py
            
        final_coords = np.array([[real_x, real_x + pw, real_y, real_y + ph]])
        
    else:
        # METHOD 2: Haar Cascade Fallback
        print("Contour failed. Falling back to Haar Cascade...")
        cascade_path_to_use = HAAR_CASCADE_PATH
        if not os.path.exists(cascade_path_to_use):
            if hasattr(cv2, 'data'):
                cascade_path_to_use = os.path.join(cv2.data.haarcascades, 'haarcascade_russian_plate_number.xml')
        
        plate_cascade = cv2.CascadeClassifier(cascade_path_to_use)
        
        if not plate_cascade.empty():
            gray = cv2.cvtColor(target_img, cv2.COLOR_BGR2GRAY)
            plates = plate_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(plates) > 0:
                plates = sorted(plates, key=lambda x: x[2]*x[3], reverse=True)
                (px, py, pw, ph) = plates[0]
                
                if vehicle_coords:
                    vx1, vy1, _, _ = vehicle_coords
                    real_x = vx1 + px
                    real_y = vy1 + py
                else:
                    real_x, real_y = px, py
                
                final_coords = np.array([[real_x, real_x + pw, real_y, real_y + ph]])
                print("Plate found via Haar.")

    if final_coords is not None:
        # Draw and Save
        xmin, xmax, ymin, ymax = final_coords[0]
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), (0, 255, 0), 3)
        cv2.imwrite(os.path.join(PREDICT_DIR, filename), image)
        return final_coords
    else:
        print("No plate detected by any method.")
        return None

def save_text(filename, text):
    name, _ = os.path.splitext(filename)
    with open(os.path.join(PREDICT_DIR, f'{name}.txt'), mode='w') as f:
        f.write(text)

def apply_plate_constraints(text):
    # Mapping dictionaries
    dict_char_to_int = {'O': '0', 'I': '1', 'J': '1', 'L': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6', 'A': '4', 'Q': '0', 'D': '0'}
    dict_int_to_char = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '6': 'G', '4': 'A'}

    # Remove non-alphanumeric characters
    clean_text = ''.join(c for c in text if c.isalnum()).upper()

    # Define format: L=Letter, D=Digit
    # Indian Standard: LL DD LL DDDD
    fmt = ['L', 'L', 'D', 'D', 'L', 'L', 'D', 'D', 'D', 'D']
    
    # Default to first 10 chars if available
    best_text = clean_text[:10] if len(clean_text) >= 10 else clean_text
    best_score = -1

    # Check length
    if len(clean_text) < 10:
        return clean_text 
    
    # Sliding window to find best 10-char match
    start_indices = [0]
    if len(clean_text) > 10:
        start_indices = range(len(clean_text) - 10 + 1)
        
    for start in start_indices:
        sub_text = clean_text[start : start+10]
        # Calculate score and candidate
        current_score = 0
        current_result = list(sub_text)
        
        for i in range(10):
            char = current_result[i]
            expected = fmt[i]
            
            match = False
            if expected == 'D':
                if char.isdigit():
                    match = True
                elif char in dict_char_to_int: # Fuzzy match
                    match = True
            elif expected == 'L':
                if char.isalpha():
                    match = True
                elif char in dict_int_to_char: # Fuzzy match
                    match = True
            
            if match:
                current_score += 1
        
        # Select best fit
        if current_score > best_score:
            best_score = current_score
            # Apply corrections
            for i in range(10):
                char = current_result[i]
                expected = fmt[i]
                if expected == 'D':
                    if char.isalpha() and char in dict_char_to_int:
                        current_result[i] = dict_char_to_int[char]
                elif expected == 'L':
                    if char.isdigit() and char in dict_int_to_char:
                        current_result[i] = dict_int_to_char[char]
            
            best_text = "".join(current_result)

    return best_text

def OCR(path, filename):
    # OCR Pipeline
    # 1. Detect Plate
    coords = object_detection(path, filename)
    
    # Handle "No Plate Found" case
    if coords is None:
        save_text(filename, "No Plate Found")
        # Create a standardized "No Plate" image
        placeholder = np.zeros((100, 400, 3), dtype=np.uint8)
        cv2.putText(placeholder, "NO PLATE FOUND", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(ROI_DIR, filename), placeholder)
        
        # Also ensure the predict image exists (just use original)
        if not os.path.exists(os.path.join(PREDICT_DIR, filename)):
            shutil.copy(path, os.path.join(PREDICT_DIR, filename))
            
        return "No Plate Found"

    xmin, xmax, ymin, ymax = coords[0]
    
    # 2. Crop Plate ROI with TIGHTENING
    img = cv2.imread(path)
    h, w, _ = img.shape
    
    box_w = xmax - xmin
    box_h = ymax - ymin
    
    # Safety crop to ensure we don't hit edge noise
    xmin = max(0, xmin + 2)
    ymin = max(0, ymin + 2)
    xmax = min(w, xmax - 2)
    ymax = min(h, ymax - 2)
    
    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(w, xmax), min(h, ymax)
    
    roi = img[ymin:ymax, xmin:xmax]
    
    if roi.size == 0 or (xmax <= xmin) or (ymax <= ymin):
         save_text(filename, "No Plate Found")
         return "No Plate Found"

    # 3. Preprocess for Tesseract
    # Increase size usually helps Tesseract with small plates
    # We use this high-res version for OCR
    roi_ocr = cv2.resize(roi, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi_ocr, cv2.COLOR_BGR2GRAY)
    magic_color = apply_brightness_contrast(gray, brightness=40, contrast=70)
    
    # IMPORTANT: Save the ROI image with FIXED DIMENSIONS for the User Interface
    # The user requested standardized output dimensions
    final_roi_display = cv2.resize(magic_color, (400, 100)) # Fixed size 400x100
    cv2.imwrite(os.path.join(ROI_DIR, filename), final_roi_display)

    # 4. Run Tesseract
    try:
        text = pt.image_to_string(magic_color, lang='eng', config='--psm 7')
        final_text = apply_plate_constraints(text)
        
        print(f"OCR Output: {final_text}")
        save_text(filename, final_text)
        return final_text
    except Exception as e:
        print(f"OCR runtime error: {e}")
        return "OCR Error"


def apply_brightness_contrast(input_img, brightness=0, contrast=0):
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        alpha_b = (highlight - shadow)/255
        gamma_b = shadow

        buf = cv2.addWeighted(input_img, alpha_b, input_img, 0, gamma_b)
    else:
        buf = input_img.copy()

    if contrast != 0:
        f = 131*(contrast + 127)/(127*(131-contrast))
        alpha_c = f
        gamma_c = 127*(1-f)

        buf = cv2.addWeighted(buf, alpha_c, buf, 0, gamma_c)

    return buf
