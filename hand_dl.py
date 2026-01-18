import cv2
import numpy as np
from collections import Counter

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera error")
    exit()

history = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI
    roi = frame[100:400, 100:400]

    # Convert to YCrCb
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)

    # Skin range in YCrCb (robust)
    lower_skin = np.array([0, 133, 77], dtype=np.uint8)
    upper_skin = np.array([255, 173, 127], dtype=np.uint8)

    mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

    # Clean mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    finger_count = 0
    if contours:
        hand = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(hand)

        if area > 3000:  # ignore noise
            x, y, w, h = cv2.boundingRect(hand)
            finger_count = min(5, max(1, h // 60))

    history.append(finger_count)
    if len(history) > 8:
        history.pop(0)

    stable = Counter(history).most_common(1)[0][0]

    cv2.rectangle(frame, (100, 100), (400, 400), (0, 255, 0), 2)
    cv2.putText(
        frame,
        f"Detected fingers: {stable}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    print("Detected fingers:", stable)

    cv2.imshow("Camera", frame)
    cv2.imshow("Skin Mask", mask)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
