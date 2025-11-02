import cv2
import math
import argparse
import sys
import os

# ---------------------------
# Load model files
# ---------------------------
faceProto = "opencv_face_detector.pbtxt"
faceModel = "opencv_face_detector_uint8.pb"
ageProto = "age_deploy.prototxt"
ageModel = "age_net.caffemodel"
genderProto = "gender_deploy.prototxt"
genderModel = "gender_net.caffemodel"

# ---------------------------
# Load network models
# ---------------------------
faceNet = cv2.dnn.readNet(faceModel, faceProto)
ageNet = cv2.dnn.readNet(ageModel, ageProto)
genderNet = cv2.dnn.readNet(genderModel, genderProto)

# Mean values and labels
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
ageList = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
           '(25-32)', '(38-43)', '(48-53)', '(60-100)']
genderList = ['Male', 'Female']


# ---------------------------
# Function to get face boxes
# ---------------------------
def getFaceBox(net, frame, conf_threshold=0.7):
    frameOpencvDnn = frame.copy()
    frameHeight, frameWidth = frameOpencvDnn.shape[:2]
    blob = cv2.dnn.blobFromImage(frameOpencvDnn, 1.0, (300, 300),
                                 [104, 117, 123], True, False)
    net.setInput(blob)
    detections = net.forward()
    bboxes = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frameWidth)
            y1 = int(detections[0, 0, i, 4] * frameHeight)
            x2 = int(detections[0, 0, i, 5] * frameWidth)
            y2 = int(detections[0, 0, i, 6] * frameHeight)
            bboxes.append([x1, y1, x2, y2])
            cv2.rectangle(frameOpencvDnn, (x1, y1), (x2, y2),
                          (0, 255, 0), int(round(frameHeight / 150)), 8)
    return frameOpencvDnn, bboxes


# ---------------------------
# Argument Parser
# ---------------------------
parser = argparse.ArgumentParser(description="Gender and Age Detection from Image")
parser.add_argument("--image", required=True, help="Path to input image")
parser.add_argument("--save", action="store_true", help="Save output image")
args = parser.parse_args()

image_path = args.image

# ---------------------------
# Load image
# ---------------------------
frame = cv2.imread(image_path)
if frame is None:
    print(f"❌ Image not found: {image_path}")
    sys.exit()

# ---------------------------
# Detect faces and predict
# ---------------------------
resultImg, faceBoxes = getFaceBox(faceNet, frame)
if not faceBoxes:
    print("⚠️ No face detected.")
else:
    for faceBox in faceBoxes:
        face = frame[max(0, faceBox[1] - 20):min(faceBox[3] + 20, frame.shape[0] - 1),
                     max(0, faceBox[0] - 20):min(faceBox[2] + 20, frame.shape[1] - 1)]

        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227),
                                     MODEL_MEAN_VALUES, swapRB=False)

        # Predict Gender
        genderNet.setInput(blob)
        genderPreds = genderNet.forward()
        gender = genderList[genderPreds[0].argmax()]

        # Predict Age
        ageNet.setInput(blob)
        agePreds = ageNet.forward()
        age = ageList[agePreds[0].argmax()]

        label = f"{gender}, {age}"
        cv2.putText(resultImg, label, (faceBox[0], faceBox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        print(f"✅ Gender: {gender}, Age: {age}")

# ---------------------------
# Display and optionally save
# ---------------------------
cv2.imshow("Gender and Age Detection", resultImg)
cv2.waitKey(0)
cv2.destroyAllWindows()

if args.save:
    output_path = os.path.splitext(image_path)[0] + "_output.jpg"
    cv2.imwrite(output_path, resultImg)
    print(f"💾 Output saved as: {output_path}")
