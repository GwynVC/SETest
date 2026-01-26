
# RUN pip install opencv-python before running this script
import cv2
import os
from datetime import datetime

# Helper: compute IoU between two bboxes (x, y, w, h)
def bbox_iou(a, b):
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[0] + a[2], b[0] + b[2])
    yB = min(a[1] + a[3], b[1] + b[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interA = interW * interH

    boxA = a[2] * a[3]
    boxB = b[2] * b[3]
    union = boxA + boxB - interA
    if union == 0:
        return 0.0
    return interA / union


def is_new_face(face, prev_faces, iou_thresh=0.3):
    for p in prev_faces:
        if bbox_iou(face, p) > iou_thresh:
            return False
    return True


# Load OpenCV's pre-trained face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Open the default webcam (0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not access the webcam")

prev_faces = []
security_dir = os.path.join(os.path.expanduser("~"), "Security_Cam")
os.makedirs(security_dir, exist_ok=True)

# Recording state
is_recording = False
video_writer = None
no_face_counter = 0
NO_FACE_THRESHOLD = 30

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(50, 50)
    )

    # Build current face list and check for new faces
    curr_faces = []
    for (x, y, w, h) in faces:
        face_rect = (int(x), int(y), int(w), int(h))
        curr_faces.append(face_rect)

    # If any faces detected, start/continue recording
    if len(curr_faces) > 0:
        no_face_counter = 0
        if not is_recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(security_dir, f"face_recording_{timestamp}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = cap.get(cv2.CAP_PROP_FPS)
            try:
                fps = float(fps)
                if fps <= 0 or fps != fps:
                    fps = 20.0
            except Exception:
                fps = 20.0
            height, width = frame.shape[0], frame.shape[1]
            video_writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))
            if video_writer.isOpened():
                is_recording = True
                print(f"Started recording: {filename}")
            else:
                video_writer = None
                print("Failed to start video writer")

        if is_recording and video_writer is not None:
            video_writer.write(frame)
    else:
        # No faces: increment counter and possibly stop recording
        no_face_counter += 1
        if is_recording and no_face_counter >= NO_FACE_THRESHOLD:
            if video_writer is not None:
                video_writer.release()
                print(f"Stopped recording and saved to: {security_dir}")
            is_recording = False
            video_writer = None

    # Draw rectangles around detected faces
    for (x, y, w, h) in curr_faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Webcam Face Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

    prev_faces = curr_faces

if is_recording and video_writer is not None:
    video_writer.release()
cap.release()
cv2.destroyAllWindows()


    