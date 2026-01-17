import pyautogui
import time
import os
from datetime import datetime

# Create screenshots folder if it doesn't exist
FOLDER_NAME = "screenshots"
os.makedirs(FOLDER_NAME, exist_ok=True)

# Ask user for time interval
interval = float(input("Enter time interval between screenshots (in seconds): "))

print("📸 Screenshot capture started. Press CTRL+C to stop.")

try:
    while True:
        # Generate timestamped filename
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"{FOLDER_NAME}/screenshot_{timestamp}.png"

        # Take screenshot
        screenshot = pyautogui.screenshot()
        screenshot.save(filename)

        print(f"Saved: {filename}")

        # Wait for next screenshot
        time.sleep(interval)

except KeyboardInterrupt:
    print("\n🛑 Screenshot capture stopped.")
