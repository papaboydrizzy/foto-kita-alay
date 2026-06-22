import cv2
import mediapipe as mp

# Kamera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("not found camera")
    exit()

# MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

while True:
    success, frame = cap.read()

    if not success:
        print("cant read frame")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    peace = False

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Titik jari
            index_tip = hand.landmark[8]
            index_pip = hand.landmark[6]

            middle_tip = hand.landmark[12]
            middle_pip = hand.landmark[10]

            ring_tip = hand.landmark[16]
            ring_pip = hand.landmark[14]

            pinky_tip = hand.landmark[20]
            pinky_pip = hand.landmark[18]

            # detect pose peace
            index_up = index_tip.y < index_pip.y
            middle_up = middle_tip.y < middle_pip.y
            ring_down = ring_tip.y > ring_pip.y
            pinky_down = pinky_tip.y > pinky_pip.y

            if index_up and middle_up and ring_down and pinky_down:
                peace = True

    if peace:
        frame = cv2.GaussianBlur(frame, (51, 51), 0)

    cv2.imshow("blur camera", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()