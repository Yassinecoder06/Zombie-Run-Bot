import os
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def test_model_on_image(image_path, model_path='best.pt', confidence_threshold=0.75):
    """
    Test the YOLOv11 model on a single image.
    
    Args:
        image_path (str): Path to the image file
        model_path (str): Path to the trained model weights
        confidence_threshold (float): Minimum confidence threshold (0.0 to 1.0)
    """
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Error: Model not found at {model_path}")
        print(f"Make sure 'best.pt' is in the project root directory")
        return
    
    try:
        print(f"📦 Loading model from '{model_path}'...")
        model = YOLO(model_path)
        
        print(f"🖼️  Loading image from '{image_path}'...")
        image = Image.open(image_path)
        original_width, original_height = image.size
        
        # Model training dimensions
        model_size = 640
        
        # Resize image to model's training size
        resized_image = image.resize((model_size, model_size), Image.Resampling.LANCZOS)
        
        # Calculate scale factors for coordinate conversion
        scale_x = original_width / model_size
        scale_y = original_height / model_size
        
        print(f"🔍 Running inference...")
        results = model.predict(resized_image, conf=0.5)  # Use 0.5 for detection, threshold later
        
        # Get results
        result = results[0]
        boxes = result.boxes.xyxy.tolist()
        confidences = result.boxes.conf.tolist()
        classes = result.boxes.cls.tolist()
        names = result.names
        
        # Filter by confidence threshold and rescale coordinates
        detections = []
        for box, conf, cls in zip(boxes, confidences, classes):
            if conf >= confidence_threshold:
                x1, y1, x2, y2 = box
                
                # Scale coordinates back to original image size
                scaled_x1 = x1 * scale_x
                scaled_y1 = y1 * scale_y
                scaled_x2 = x2 * scale_x
                scaled_y2 = y2 * scale_y
                
                detections.append({
                    'box': [scaled_x1, scaled_y1, scaled_x2, scaled_y2],
                    'confidence': conf,
                    'class': names[int(cls)],
                    'class_id': int(cls)
                })
        
        # Display results
        print("\n" + "="*60)
        print(f"📊 DETECTION RESULTS")
        print("="*60)
        print(f"Image: {image_path}")
        print(f"Original Size: {original_width}x{original_height}")
        print(f"Model: {model_path}")
        print(f"Confidence Threshold: {confidence_threshold}")
        print(f"Total Detections: {len(detections)}")
        print("="*60)
        
        if len(detections) == 0:
            print("❌ No objects detected above the confidence threshold.")
        else:
            for i, det in enumerate(detections, 1):
                x1, y1, x2, y2 = det['box']
                print(f"\n✅ Detection #{i}")
                print(f"   Class: {det['class']}")
                print(f"   Confidence: {det['confidence']:.2%}")
                print(f"   Bounding Box: ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
        
        print("\n" + "="*60)
        
        # Visualize results
        visualize_results(image, detections)
        
    except Exception as e:
        print(f"❌ Error during inference: {str(e)}")


def visualize_results(image, detections):
    """
    Visualize detection results on the image.
    
    Args:
        image (PIL.Image): The input image
        detections (list): List of detection dictionaries
    """
    try:
        fig, ax = plt.subplots(1, figsize=(12, 8))
        ax.imshow(image)
        ax.set_title(f'Detection Results - {len(detections)} object(s) found')
        
        # Draw bounding boxes
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det['box']
            width = x2 - x1
            height = y2 - y1
            
            # Create rectangle
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2, edgecolor='r', facecolor='none'
            )
            ax.add_patch(rect)
            
            # Add label
            label = f"{det['class']} ({det['confidence']:.2%})"
            ax.text(
                x1, y1 - 10,
                label,
                color='white',
                fontsize=10,
                bbox=dict(facecolor='red', alpha=0.7)
            )
        
        ax.axis('off')
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"⚠️  Could not display visualization: {str(e)}")


def main():
    """Main function to run model testing."""
    
    print("\n" + "="*60)
    print("🤖 YOLO11 Model Tester")
    print("="*60 + "\n")
    
    # Get image path from user
    image_path = input("Enter the path to your test image: ").strip()
    
    # Remove quotes if user added them
    image_path = image_path.strip('"').strip("'")
    
    # Get confidence threshold
    try:
        conf_input = input("Enter confidence threshold (0.0-1.0) [default: 0.75]: ").strip()
        confidence = float(conf_input) if conf_input else 0.75
        
        if not 0.0 <= confidence <= 1.0:
            print("⚠️  Confidence must be between 0.0 and 1.0. Using default 0.75")
            confidence = 0.75
    except ValueError:
        print("⚠️  Invalid input. Using default confidence 0.75")
        confidence = 0.75
    
    # Test the model
    test_model_on_image(image_path, 'best.pt', confidence)


if __name__ == "__main__":
    main()
