import sys
import cv2
from plate_tools import find_plates

# Usage: python detect_image.py car.jpg
image = cv2.imread(sys.argv[1])
if image is None:
    print("Error: Cannot open", sys.argv[1])
    exit()

plates = find_plates(image)
for i, (x, y, w, h) in enumerate(plates, start=1):
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(image, "Plate", (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

cv2.imwrite("result.jpg", image)
print("Plates found:", len(plates))
print("Saved: result.jpg")
