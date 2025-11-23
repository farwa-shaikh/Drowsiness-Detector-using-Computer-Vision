import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from cvzone.PlotModule import LivePlot

cap = cv2.VideoCapture(0)

detector = FaceMeshDetector(maxFaces=1)

# Plot for debugging
plotY = LivePlot(640, 360, [15, 45], invert=True)

# Eye landmark indices (CVZone mesh)
LEFT_EYE = [159, 23, 130, 243]   # up, down, left, right
RIGHT_EYE = [386, 253, 463, 359] # up, down, left, right

ratio_history = []
EAR_SMOOTHING = 5

blinkCounter = 0
blinkCooldown = 0
color = (255, 0, 255)

# Drowsiness parameters
CLOSE_THRESHOLD = None  # Adaptive threshold
CLOSED_EYE_FRAMES = 0
DROWSY_FRAME_LIMIT = 15   # ~0.5 seconds at 30fps
DROWSY = False

def get_EAR(face, eye):
    up = face[eye[0]]
    down = face[eye[1]]
    left = face[eye[2]]
    right = face[eye[3]]

    ver, _ = detector.findDistance(up, down)
    hor, _ = detector.findDistance(left, right)

    ear = ver / hor
    return ear * 100


while True:
    success, img = cap.read()
    if not success:
        print("Camera not found!")
        break

    img, faces = detector.findFaceMesh(img, draw=False)

    if faces:
        face = faces[0]

        # EAR for both eyes
        leftEAR = get_EAR(face, LEFT_EYE)
        rightEAR = get_EAR(face, RIGHT_EYE)
        ear = (leftEAR + rightEAR) / 2

        # Smoothing (moving average)
        ratio_history.append(ear)
        if len(ratio_history) > EAR_SMOOTHING:
            ratio_history.pop(0)
        ear_smoothed = sum(ratio_history) / len(ratio_history)

        # Adaptive threshold initialization
        if CLOSE_THRESHOLD is None:
            CLOSE_THRESHOLD = ear_smoothed * 0.75  # threshold set to 75% of user’s normal EAR

        # -------------- Blink Detection ----------------
        if ear_smoothed < CLOSE_THRESHOLD and blinkCooldown == 0:
            blinkCounter += 1
            blinkCooldown = 8
            color = (0, 255, 0)

        if blinkCooldown > 0:
            blinkCooldown -= 1
            if blinkCooldown == 0:
                color = (255, 0, 255)

        # -------------- Drowsiness Detection ----------------
        if ear_smoothed < CLOSE_THRESHOLD:
            CLOSED_EYE_FRAMES += 1
        else:
            CLOSED_EYE_FRAMES = 0
            DROWSY = False

        if CLOSED_EYE_FRAMES > DROWSY_FRAME_LIMIT:
            DROWSY = True

        # ----------------------------------------------------
        cvzone.putTextRect(img, f'Blink Count: {blinkCounter}', (50, 100), colorR=color)

        if DROWSY:
            cv2.putText(img, "Wake up! Farwa", (160, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)

        # Plot
        imgPlot = plotY.update(ear_smoothed, color)

        # resize + stack
        img = cv2.resize(img, (640, 360))
        imgStack = cvzone.stackImages([img, imgPlot], 2, 1)
    else:
        img = cv2.resize(img, (640, 360))
        imgStack = cvzone.stackImages([img, img], 2, 1)

    cv2.imshow("Drowsiness Detection by Farwa", imgStack)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()