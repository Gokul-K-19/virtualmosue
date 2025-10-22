import cv2
import mediapipe as mp
import pyautogui

# Initialize MediaPipe Hand model
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Get screen size for mapping
screen_width, screen_height = pyautogui.size()

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert BGR → RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Draw hand landmarks
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get landmark positions for index finger tip (8) and thumb tip (4)
            index_finger = hand_landmarks.landmark[8]
            thumb = hand_landmarks.landmark[4]

            # Convert normalized coordinates to pixel coordinates
            index_x = int(index_finger.x * w)
            index_y = int(index_finger.y * h)

            thumb_x = int(thumb.x * w)
            thumb_y = int(thumb.y * h)

            # Map to screen coordinates
            screen_x = int(index_finger.x * screen_width)
            screen_y = int(index_finger.y * screen_height)

            # Move the mouse
            pyautogui.moveTo(screen_x, screen_y)

            # Draw circles for visualization
            cv2.circle(frame, (index_x, index_y), 10, (255, 0, 0), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 255, 0), -1)

            # Distance between thumb and index finger
            distance = ((thumb_x - index_x) ** 2 + (thumb_y - index_y) ** 2) ** 0.5

            # If fingers are close — perform a click
            if distance < 30:
                pyautogui.click()
                cv2.putText(frame, "Click!", (index_x, index_y - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Virtual Mouse", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
