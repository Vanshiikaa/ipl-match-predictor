import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load the trained model, scaler, and label encoder
model = joblib.load('svm_sign_language_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Open webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]

            min_x, min_y = min(x_coords), min(y_coords)
            data_aux = []
            for landmark in hand_landmarks.landmark:
                data_aux.append(landmark.x - min_x)
                data_aux.append(landmark.y - min_y)

            expected_feature_length = 84
            if len(data_aux) < expected_feature_length:
                data_aux = np.pad(data_aux, (0, expected_feature_length - len(data_aux)), mode='constant')
            elif len(data_aux) > expected_feature_length:
                data_aux = data_aux[:expected_feature_length]

            data_scaled = scaler.transform([data_aux])

            # Get prediction probabilities
            probs = model.predict_proba(data_scaled)[0]
            prediction = np.argmax(probs)
            predicted_label = label_encoder.inverse_transform([prediction])[0]
            confidence = probs[prediction]  # Decimal value like 0.67

            # Display predicted label and confidence
            text = f"{predicted_label} ({confidence:.2f})"
            cv2.putText(frame, f"Prediction: {text}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

            mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

