import cv2


def find_plates(frame):
    """Return a list of (x, y, w, h) boxes that look like number plates."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)      # remove noise, keep edges
    edges = cv2.Canny(gray, 30, 200)                  # find edges
    edges = cv2.dilate(edges, None, iterations=1)     # join broken edges

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = frame.shape[0] * frame.shape[1]
    plates = []

    for contour in contours:
        # A plate is a shape with 4 corners
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.018 * perimeter, True)
        if len(corners) != 4:
            continue

        x, y, w, h = cv2.boundingRect(corners)
        ratio = w / float(h)
        area = w * h

        # A plate is wide (2 to 6 times wider than tall) and not too small/big
        if not (2.0 <= ratio <= 6.0 and 0.002 * frame_area < area < 0.25 * frame_area):
            continue

        # A plate has letters inside, so it has many edges. A window or
        # a plain panel has almost none.
        inner = edges[y + h // 6: y + h - h // 6, x + w // 20: x + w - w // 20]
        if inner.size == 0 or (inner > 0).mean() < 0.08:
            continue
        plates.append((x, y, w, h))

    # Remove boxes that are inside another box
    plates = [p for p in plates if not any(
        q != p and q[0] <= p[0] and q[1] <= p[1] and
        q[0] + q[2] >= p[0] + p[2] and q[1] + q[3] >= p[1] + p[3]
        for q in plates)]
    return plates
