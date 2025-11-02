import cv2
import mediapipe as mp
import numpy as np
import screen_brightness_control as sbc
import math

# Initialize Mediapipe Hand Detector
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Get initial brightness level
last_brightness = sbc.get_brightness(display=0)[0]  # Get current brightness

# Start capturing video
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    # Convert to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    hand_detected = False  # Flag to check if a hand is detected

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get landmarks for middle finger tip (12) and wrist (0)
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            if len(lm_list) >= 13:  # Ensure we have at least 13 landmarks
                x1, y1 = lm_list[0]   # Wrist
                x2, y2 = lm_list[12]  # Middle finger tip

                # Draw circles and line
                cv2.circle(img, (x1, y1), 10, (255, 0, 0), cv2.FILLED)
                cv2.circle(img, (x2, y2), 10, (255, 0, 0), cv2.FILLED)
                cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

                # Calculate vertical distance
                vertical_distance = abs(y2 - y1)  # Absolute difference in y-coordinates

                # Normalize brightness (map vertical distance 50-300 to 0-100%)
                new_brightness = np.interp(vertical_distance, [50, 300], [0, 100])

                # Update brightness
                last_brightness = int(new_brightness)  # Store last brightness level
                sbc.set_brightness(last_brightness)  
                hand_detected = True  # Hand detected

                # Display brightness level
                bright_bar = np.interp(vertical_distance, [50, 300], [400, 150])  # Map for UI
                bright_percent = np.interp(vertical_distance, [50, 300], [0, 100])  # Map for percentage

                cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 255), 3)  # Brightness bar outline
                cv2.rectangle(img, (50, int(bright_bar)), (85, 400), (0, 255, 255), cv2.FILLED)  # Fill bar
                cv2.putText(img, f'{int(bright_percent)}%', (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # If no hand is detected, keep last brightness level
    if not hand_detected:
        sbc.set_brightness(last_brightness)

    cv2.imshow("Brightness Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()




