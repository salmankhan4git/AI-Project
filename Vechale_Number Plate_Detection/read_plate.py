import sys
import cv2
import easyocr
from plate_tools import find_plates

# Usage: python read_plate.py car.jpg
# First run downloads the text-reading model (internet needed once).
image = cv2.imread(sys.argv[1])
if image is None:
    print("Error: Cannot open", sys.argv[1])
    exit()

reader = easyocr.Reader(["en"], gpu=False)
plates = find_plates(image)
print("Plates found:", len(plates))

for (x, y, w, h) in plates:
    crop = image[y:y + h, x:x + w]
    text = " ".join(reader.readtext(crop, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789- "))
    print("Plate text:", text if text else "(could not read)")
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(image, text, (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

cv2.imwrite("result.jpg", image)
print("Saved: result.jpg")
