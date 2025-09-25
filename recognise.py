import face_recognition
import cv2
import numpy as np
import os
import sys

known_face_encodings = []
known_face_names = []
KNOWN_FACES_DIR = "known_faces"

if not os.path.isdir(KNOWN_FACES_DIR):
    print(f"Error: Directory '{KNOWN_FACES_DIR}' not found.")
    print("Please create a folder named 'known_faces' and place images of people there.")
    sys.exit(1)

for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.endswith((".jpg", ".png")):
        image_path = os.path.join(KNOWN_FACES_DIR, filename)
        name = os.path.splitext(filename)[0].replace('_', ' ').capitalize()

        try:
            known_image = face_recognition.load_image_file(image_path)
            known_encoding = face_recognition.face_encodings(known_image)
            
            if len(known_encoding) > 0:
                known_face_encodings.append(known_encoding[0])
                known_face_names.append(name)
            else:
                print(f"Warning: No face found in {filename}. Skipping.")
        except Exception as e:
             print(f"Error loading or processing {filename}: {e}")

if not known_face_encodings:
    print("Error: No valid faces were loaded from the 'known_faces' directory. Exiting.")
    sys.exit(1)
    
print(f"Successfully loaded {len(known_face_encodings)} known faces.")


video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    print("Error: Could not open camera (index 0).")
    print("Try changing the index (e.g., cv2.VideoCapture(1)) or check if another application is using the camera.")
    sys.exit(1)


while True:
    ret, frame = video_capture.read()

    if not ret or frame is None:
        print("Error: Failed to read frame from camera. Exiting loop.")
        break
  
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    # Loop through each face found in the current frame
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
        name = "Unknown"

        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)

        if matches[best_match_index]:
            name = known_face_names[best_match_index]

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
        
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.7, (255, 255, 255), 1)

    cv2.imshow('Face Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()