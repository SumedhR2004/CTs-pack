import cv2
import mediapipe as mp
import numpy as np
import time

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
time.sleep(2)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.6)

particles = []
frame_count = 0
sphere_intensity = 0.0

def get_palm_center(hand, w, h):
    lm = hand.landmark
    cx = int(np.mean([lm[i].x for i in [0,5,9,13,17]]) * w)
    cy = int(np.mean([lm[i].y for i in [0,5,9,13,17]]) * h)
    return cx, cy

def spawn_sphere_particles(cx, cy, radius, intensity):
    count = int(10 * intensity)
    for _ in range(count):
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(radius * 0.5, radius * 1.3)
        x = cx + r * np.cos(angle)
        y = cy + r * np.sin(angle)
        vx = np.cos(angle) * np.random.uniform(0.5, 2.5) * intensity
        vy = np.sin(angle) * np.random.uniform(0.5, 2.5) * intensity - 1
        particles.append([x, y, vx, vy, np.random.uniform(0.3, 0.8), 'sphere'])

def spawn_band_particles(cx1, cy1, cx2, cy2, intensity):
    steps = 20
    for i in range(steps):
        t = np.random.uniform(0, 1)
        x = cx1 + (cx2 - cx1) * t
        y = cy1 + (cy2 - cy1) * t
        spread = np.random.uniform(-15, 15) * intensity
        nx = -(cy2 - cy1) / (np.linalg.norm([cx2-cx1, cy2-cy1]) + 1e-5)
        ny = (cx2 - cx1) / (np.linalg.norm([cx2-cx1, cy2-cy1]) + 1e-5)
        x += nx * spread
        y += ny * spread
        vx = np.random.uniform(-1, 1)
        vy = np.random.uniform(-3, -1) * intensity
        particles.append([x, y, vx, vy, np.random.uniform(0.2, 0.6), 'band'])

def update_and_draw_particles(frame):
    global particles
    new_particles = []
    for p in particles:
        x, y, vx, vy, life, ptype = p
        x += vx
        y += vy
        vy += 0.05
        life -= 0.04
        if life > 0 and 0 < int(x) < frame.shape[1] and 0 < int(y) < frame.shape[0]:
            alpha = min(life / 0.8, 1.0)
            if ptype == 'sphere':
                if alpha > 0.7: color = (220, 240, 255)
                elif alpha > 0.4: color = (0, 160, 255)
                else: color = (0, 50, 200)
                size = max(1, int(4 * alpha))
            else:
                if alpha > 0.6: color = (180, 210, 255)
                elif alpha > 0.3: color = (0, 120, 255)
                else: color = (0, 40, 180)
                size = max(1, int(3 * alpha))
            cv2.circle(frame, (int(x), int(y)), size, color, -1)
            new_particles.append([x, y, vx, vy, life, ptype])
    particles[:] = new_particles

def draw_sphere(frame, cx, cy, radius, intensity, frame_count):
    pulse = int(6 * np.sin(frame_count * 0.25) * intensity)
    r = max(5, int(radius * intensity) + pulse)

    # Outer dark red glow
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r + 25, (0, 15, 150), -1)
    cv2.addWeighted(overlay, 0.2 * intensity, frame, 1 - 0.2 * intensity, 0, frame)

    # Mid orange
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r + 10, (0, 80, 230), -1)
    cv2.addWeighted(overlay, 0.3 * intensity, frame, 1 - 0.3 * intensity, 0, frame)

    # Inner bright
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), r, (0, 160, 255), -1)
    cv2.addWeighted(overlay, 0.4 * intensity, frame, 1 - 0.4 * intensity, 0, frame)

    # White hot core
    cv2.circle(frame, (cx, cy), max(1, r - 15), (200, 230, 255), -1)
    cv2.circle(frame, (cx, cy), max(1, r - 25), (255, 255, 255), -1)

def draw_energy_band(frame, cx1, cy1, cx2, cy2, intensity, frame_count):
    # Wavy energy band between two palms
    steps = 40
    prev = None
    for i in range(steps + 1):
        t = i / steps
        x = int(cx1 + (cx2 - cx1) * t)
        y = int(cy1 + (cy2 - cy1) * t)
        wave = int(np.sin(t * 10 + frame_count * 0.3) * 18 * intensity)
        nx = -(cy2 - cy1) / (np.linalg.norm([cx2-cx1, cy2-cy1]) + 1e-5)
        ny = (cx2 - cx1) / (np.linalg.norm([cx2-cx1, cy2-cy1]) + 1e-5)
        x += int(nx * wave)
        y += int(ny * wave)
        if prev:
            cv2.line(frame, prev, (x, y), (0, 30, 180), max(1, int(8 * intensity)))
            cv2.line(frame, prev, (x, y), (0, 120, 255), max(1, int(4 * intensity)))
            cv2.line(frame, prev, (x, y), (180, 220, 255), max(1, int(1 * intensity)))
        prev = (x, y)

def draw_rim_lighting(frame, cx, cy, intensity):
    dark = (frame * (1 - 0.5 * intensity)).astype(np.uint8)
    glow = np.zeros_like(frame, dtype=np.float32)
    cv2.circle(glow, (cx, cy), 300, (0.1, 0.2, 0.5), -1)
    glow = cv2.GaussianBlur(glow, (101, 101), 0)
    frame[:] = np.clip(dark.astype(np.float32) + glow * 255 * 0.5 * intensity, 0, 255).astype(np.uint8)

def draw_chromatic_aberration(frame, cx, cy, intensity):
    b, g, r = cv2.split(frame)
    offset = int(4 * intensity)
    h_f, w_f = frame.shape[:2]
    M_r = np.float32([[1,0,offset],[0,1,0]])
    M_b = np.float32([[1,0,-offset],[0,1,0]])
    r = cv2.warpAffine(r, M_r, (w_f, h_f))
    b = cv2.warpAffine(b, M_b, (w_f, h_f))
    aberrated = cv2.merge([b, g, r])
    mask = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), 250, 255, -1)
    mask = cv2.GaussianBlur(mask, (51, 51), 0)
    mask_3d = np.stack([mask]*3, axis=2) / 255.0
    frame[:] = (aberrated * mask_3d + frame * (1 - mask_3d)).astype(np.uint8)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    frame_count += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    hand_data = []

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            cx, cy = get_palm_center(hand, w, h)
            hand_data.append((cx, cy))

    if len(hand_data) == 2:
        cx1, cy1 = hand_data[0]
        cx2, cy2 = hand_data[1]
        mid_x = (cx1 + cx2) // 2
        mid_y = (cy1 + cy2) // 2

        # Sphere size based on hand distance
        dist = np.linalg.norm([cx2-cx1, cy2-cy1])
        sphere_radius = int(dist / 3)

        # Build intensity
        sphere_intensity = min(sphere_intensity + 0.05, 1.0)

        draw_rim_lighting(frame, mid_x, mid_y, sphere_intensity)
        draw_energy_band(frame, cx1, cy1, cx2, cy2, sphere_intensity, frame_count)
        draw_sphere(frame, mid_x, mid_y, sphere_radius, sphere_intensity, frame_count)
        draw_sphere(frame, cx1, cy1, 30, sphere_intensity * 0.6, frame_count)
        draw_sphere(frame, cx2, cy2, 30, sphere_intensity * 0.6, frame_count)
        spawn_sphere_particles(mid_x, mid_y, sphere_radius, sphere_intensity)
        spawn_band_particles(cx1, cy1, cx2, cy2, sphere_intensity)
        draw_chromatic_aberration(frame, mid_x, mid_y, sphere_intensity)

    else:
        sphere_intensity = max(sphere_intensity - 0.08, 0.0)

    update_and_draw_particles(frame)

    cv2.imshow('Sukuna — Part 2: Sphere', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()