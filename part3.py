import cv2
import mediapipe as mp
import numpy as np
import time

# --- INITIALIZATION ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Check if camera opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Camera Warmup: Some Windows 11 drivers need a few frames to stabilize
for i in range(10):
    cap.read()
    time.sleep(0.1)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2, 
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

particles = []
frame_count = 0
arrow_intensity = 0.0

# --- FEATURES (Logic Unchanged) ---

def is_draw_hand(hand):
    lm = hand.landmark
    # Check if index and middle are up, others down
    index_up   = lm[8].y < lm[6].y < lm[5].y
    middle_up  = lm[12].y < lm[10].y < lm[9].y
    ring_down  = lm[16].y > lm[14].y
    pinky_down = lm[20].y > lm[18].y
    return index_up and middle_up and ring_down and pinky_down

def get_fingertip_center(hand, w, h):
    lm = hand.landmark
    tx = int((lm[8].x + lm[12].x) / 2 * w)
    ty = int((lm[8].y + lm[12].y) / 2 * h)
    return tx, ty

def spawn_burst_particles(tx, ty, intensity):
    for _ in range(int(30 * intensity)):
        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(2, 8) * intensity
        vx = np.cos(angle) * speed
        vy = np.sin(angle) * speed
        r = np.random.uniform(0, 40 * intensity)
        x = tx + np.cos(angle) * r
        y = ty + np.sin(angle) * r
        particles.append([x, y, vx, vy, np.random.uniform(0.3, 0.8), 'burst'])

    for _ in range(int(15 * intensity)):
        angle = np.random.uniform(0, 2 * np.pi)
        speed = np.random.uniform(5, 14) * intensity
        vx = np.cos(angle) * speed
        vy = np.sin(angle) * speed
        particles.append([tx, ty, vx, vy, np.random.uniform(0.2, 0.5), 'streak'])

    for _ in range(int(4 * intensity)):
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(10, 60 * intensity)
        x = tx + np.cos(angle) * r
        y = ty + np.sin(angle) * r
        particles.append([x, y, 0, 0, np.random.uniform(0.05, 0.15), 'glitch'])

def update_and_draw_particles(frame):
    global particles
    new_particles = []
    for p in particles:
        x, y, vx, vy, life, ptype = p
        x += vx * 0.3
        y += vy * 0.3
        life -= 0.05
        if life > 0 and 0 < int(x) < frame.shape[1] and 0 < int(y) < frame.shape[0]:
            alpha = min(life / 0.8, 1.0)
            if ptype == 'burst':
                color = (0, 160, 255) if alpha > 0.4 else (0, 50, 200)
                cv2.circle(frame, (int(x), int(y)), max(1, int(4*alpha)), color, -1)
            elif ptype == 'streak':
                color = (0, 130, 255) if alpha > 0.5 else (0, 40, 190)
                cv2.circle(frame, (int(x), int(y)), max(1, int(2*alpha)), color, -1)
            elif ptype == 'glitch':
                gw, gh = np.random.randint(4, 14), np.random.randint(2, 7)
                cv2.rectangle(frame, (int(x)-gw, int(y)-gh), (int(x)+gw, int(y)+gh), (180, 220, 255), -1)
            new_particles.append([x, y, vx, vy, life, ptype])
    particles[:] = new_particles

def draw_forward_burst(frame, tx, ty, intensity, frame_count):
    pulse = int(8 * np.sin(frame_count * 0.3))
    jitter = int(np.sin(frame_count * 1.5) * 3 * intensity)
    for r_offset, color, alpha in [(70+pulse, (0,15,150), 0.15), (50+pulse, (0,60,210), 0.25), (20+pulse, (0,180,255), 0.6)]:
        overlay = frame.copy()
        cv2.circle(overlay, (tx+jitter, ty+jitter), max(1, int(r_offset*intensity)), color, -1)
        cv2.addWeighted(overlay, alpha*intensity, frame, 1-alpha*intensity, 0, frame)
    cv2.circle(frame, (tx,ty), max(1,int(12*intensity)), (200,230,255), -1)

def draw_arm_fire(frame, hand, w, h, intensity):
    lm = hand.landmark
    for point_list in [[0,5,6,7,8], [0,9,10,11,12]]:
        for i in range(len(point_list)-1):
            p1, p2 = lm[point_list[i]], lm[point_list[i+1]]
            x1, y1, x2, y2 = int(p1.x*w), int(p1.y*h), int(p2.x*w), int(p2.y*h)
            cv2.line(frame, (x1,y1), (x2,y2), (0,100,255), max(1, int(5*intensity)))

def draw_rim_lighting(frame, cx, cy, intensity):
    # Performance safety: Ensure cx, cy are within frame bounds
    cx, cy = np.clip(cx, 0, frame.shape[1]), np.clip(cy, 0, frame.shape[0])
    dark = (frame * (1 - 0.4*intensity)).astype(np.uint8)
    glow = np.zeros_like(frame, dtype=np.float32)
    cv2.circle(glow, (cx,cy), 300, (0.1, 0.2, 0.5), -1)
    glow = cv2.GaussianBlur(glow, (51,51), 0)
    frame[:] = np.clip(dark.astype(np.float32) + glow*255*intensity, 0, 255).astype(np.uint8)

def draw_chromatic_aberration(frame, cx, cy, intensity):
    if intensity < 0.1: return
    b,g,r = cv2.split(frame)
    offset = int(4*intensity)
    rows, cols = frame.shape[:2]
    r = np.roll(r, offset, axis=1)
    b = np.roll(b, -offset, axis=1)
    frame[:] = cv2.merge([b,g,r])

# --- MAIN LOOP ---
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    frame_count += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    draw_hand = None
    # Fix: Ensure result.multi_hand_landmarks is not None before iterating
    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            if is_draw_hand(hand):
                draw_hand = hand
                break

    if draw_hand:
        arrow_intensity = min(arrow_intensity + 0.08, 1.0)
        tx, ty = get_fingertip_center(draw_hand, w, h)
        
        # Apply FX
        draw_rim_lighting(frame, tx, ty, arrow_intensity)
        draw_arm_fire(frame, draw_hand, w, h, arrow_intensity)
        draw_forward_burst(frame, tx, ty, arrow_intensity, frame_count)
        spawn_burst_particles(tx, ty, arrow_intensity)
        draw_chromatic_aberration(frame, tx, ty, arrow_intensity)
    else:
        arrow_intensity = max(arrow_intensity - 0.1, 0.0)

    update_and_draw_particles(frame)

    cv2.imshow('Sukuna — Fire Arrow', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()