import threading
import pyautogui
import keyboard
from PIL import Image
from ultralytics import YOLO
import time


def main():
    # Load the trained model
    model = YOLO('best.pt')
    
    # Screen dimensions
    screen_width = 1920
    screen_height = 1080
    
    # Model training dimensions
    model_size = 640
    
    # Confidence threshold
    confidence_threshold = 0.3 
    
    pyautogui.FAILSAFE = False
    
    print("Money detector started. Press 'q' to stop.")
    print(f"Screen: {screen_width}x{screen_height}")
    print(f"Model trained on: {model_size}x{model_size}")
    print("When money is detected: Click on it")
    print("When no money is detected: Press Space")
    
    stop_event = threading.Event()
    
    def detection_loop():
        while not stop_event.is_set():
            try:
                # Take full screen screenshot
                screenshot = pyautogui.screenshot()
                
                # Resize to model's training size (640x640) for inference
                resized_screenshot = screenshot.resize((model_size, model_size), Image.Resampling.LANCZOS)
                
                # Calculate scale factors for coordinate conversion
                scale_x = screen_width / model_size
                scale_y = screen_height / model_size
                
                # Run inference on resized image
                results = model([resized_screenshot], conf=0.3)
                boxes = results[0].boxes.xyxy.tolist()
                classes = results[0].boxes.cls.tolist()
                names = results[0].names
                confidences = results[0].boxes.conf.tolist()
                
                money_found = False
                money_location = None
                money_confidence = 0
                
                # Process results
                for box, cls, conf in zip(boxes, classes, confidences):
                    x1, y1, x2, y2 = box
                    
                    # Scale coordinates from 640x640 back to 1920x1080
                    scaled_x1 = x1 * scale_x
                    scaled_y1 = y1 * scale_y
                    scaled_x2 = x2 * scale_x
                    scaled_y2 = y2 * scale_y
                    
                    # Calculate center in original screen coordinates
                    center_x = (scaled_x1 + scaled_x2) / 2
                    center_y = (scaled_y1 + scaled_y2) / 2
                    
                    name = names[int(cls)]
                    
                    # Check if this is money with high confidence
                    if name == "money" and conf >= confidence_threshold:
                        money_found = True
                        money_location = (center_x, center_y)
                        money_confidence = conf
                        print(f"Money detected! Confidence: {conf:.2f}, Location: ({center_x:.0f}, {center_y:.0f})")
                        break
                
                # Click on money if found, otherwise press space
                if money_found and money_location:
                    pyautogui.click(money_location[0], money_location[1])
                else:
                    pyautogui.press('space')
                
                # Small delay to avoid excessive clicking
                time.sleep(0.0001)
                
            except Exception as e:
                print(f"Error: {e}")
                time.sleep(0.5)
    
    # Start detection thread
    detection_thread = threading.Thread(target=detection_loop, daemon=True)
    detection_thread.start()
    
    # Wait for 'q' key to quit
    keyboard.wait('q')
    
    # Stop the detection loop
    stop_event.set()
    detection_thread.join(timeout=2)
    
    print("Program stopped.")
    print("Program stopped.")


if __name__ == "__main__":
    main()
