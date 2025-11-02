import cv2
import math

# Load pre-trained models
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"

ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"

genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

# Mean values for model normalization
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Age and gender lists
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)',
           '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']

# Load networks
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)
faceNet = cv2.dnn.readNet(faceModel, faceProto)

# Use OpenCV DNN with CPU (set to CUDA if you have GPU support)
ageNet.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
ageNet.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
genderNet.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
genderNet.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
faceNet.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
faceNet.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


# Function to detect faces
def getFaceBox(net, frame, conf_threshold=0.7):
    frameOpencvDnn = frame.copy()
    frameHeight = frameOpencvDnn.shape[0]
    frameWidth = frameOpencvDnn.shape[1]
    blob = cv2.dnn.blobFromImage(
        frameOpencvDnn, 1.0, (300, 300), [104, 117, 123], True, False)
    net.setInput(blob)
    detections = net.forward()
    faceBoxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            faceBoxes.append([x1, y1, x2, y2])
            cv2.rectangle(frameOpencvDnn, (x1, y1),
                          (x2, y2), (0, 255, 0), int(round(frameHeight / 150)), 8)
    return frameOpencvDnn, faceBoxes


# Start webcam
video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
padding = 20

print("Starting camera... Press 'q' to quit.\n")

while True:
    hasFrame, frame = video.read()
    if not hasFrame:
        cv2.waitKey()
        break

    resultImg, faceBoxes = getFaceBox(faceNet, frame)

    if not faceBoxes:
        cv2.putText(resultImg, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        for faceBox in faceBoxes:
            x1, y1, x2, y2 = faceBox

            # Crop and preprocess face
            face = frame[max(0, y1 - padding):min(y2 + padding, frame.shape[0] - 1),
                         max(0, x1 - padding):min(x2 + padding, frame.shape[1] - 1)]

            blob = cv2.dnn.blobFromImage(
                face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

            # Predict gender
            genderNet.setInput(blob)
            genderPreds = genderNet.forward()
            gender = genderList[genderPreds[0].argmax()]

            # Predict age
            ageNet.setInput(blob)
            agePreds = ageNet.forward()
            age = ageList[agePreds[0].argmax()]

            # ✅ Print only once per detection
            label = f"Gender: {gender}, Age: {age}"
            print(label)

            # Show on image
            cv2.putText(resultImg, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("Gender and Age Detection", resultImg)

    # Press 'q' to quit
    if cv2.waitKey(1000) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()