import cv2
import os

# Create folder if not exists
save_folder = "captured_faces"
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

img_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face Detected",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        "Press C to Capture | Q to Quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.imshow("Face Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Capture Image
    if key == ord('c'):
        img_name = os.path.join(
            save_folder,
            f"face_{img_count}.jpg"
        )

        cv2.imwrite(img_name, frame)
        print(f"Image Saved: {img_name}")

        img_count += 1

    # Quit
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()