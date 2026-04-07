import cv2
import mediapipe as mp
import numpy as np
import time

def init_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    time.sleep(1)
    return cap

cap = init_camera()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

fx, fy = 0, 0
vx, vy = 0, 0
trail = []

while True:
    try:
        if not cap.isOpened():
            print("Reopening camera...")
            cap.release()
            cap = init_camera()
            continue

        ret, frame = cap.read()

        # 🔥 if frame fails → retry instead of closing
        if not ret or frame is None:
            print("Frame dropped...")
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        output = frame.copy()
        overlay = np.zeros_like(frame)

        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                cx = int(hand.landmark[9].x * w)
                cy = int(hand.landmark[9].y * h)

                dx = cx - fx
                dy = cy - fy

                vx += dx * 0.22
                vy += dy * 0.22

                vx *= 0.7
                vy *= 0.7

                fx += vx
                fy += vy

                trail.append((int(fx), int(fy)))
                if len(trail) > 30:
                    trail.pop(0)

        # 🔥 draw flame
        for i in range(1, len(trail)):
            x1, y1 = trail[i-1]
            x2, y2 = trail[i]

            t = i / len(trail)
            thickness = int(30 * t)

            if t > 0.75:
                color = (255,255,255)
            elif t > 0.5:
                color = (0,255,255)
            elif t > 0.25:
                color = (0,165,255)
            else:
                color = (0,69,255)

            cv2.line(overlay, (x1,y1), (x2,y2), color, thickness)

        if len(trail) > 0:
            cv2.circle(overlay, trail[-1], 25, (255,255,255), -1)

        overlay = cv2.GaussianBlur(overlay, (25,25), 0)
        output = cv2.addWeighted(output, 1, overlay, 0.9, 0)

        cv2.imshow("🔥 Sticky Fire", output)

        # only exit manually
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print("Error:", e)
        continue

cap.release()
cv2.destroyAllWindows()