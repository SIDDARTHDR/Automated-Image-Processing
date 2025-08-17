import cv2
import torch
import numpy as np
from torchvision import transforms
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
import os
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import time
import json
import os

# Get the absolute path to the current script (face_recognition.py)
base_dir = os.path.dirname(os.path.abspath(__file__))
json_path = os.path.join(base_dir, "user_data.json")

# Load user data from JSON
with open(json_path, "r") as f:
    user_info = json.load(f)

# Device setup (Use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load FaceNet model (pretrained on VGGFace2)
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# Use MTCNN for face detection
mtcnn = MTCNN(keep_all=False, device=device)

# Paths
dataset_path = "C:/Users/R SIDDARTH/OneDrive/Desktop/Face-Recog/datasets/"
embeddings_path = "face_embeddings.pkl"

# Load stored embeddings
if os.path.exists(embeddings_path):
    with open(embeddings_path, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

def extract_face(img):
    """Detects and extracts a single face from an image using MTCNN."""
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)

    face = mtcnn(img_pil)
    if face is None:
        print("❌ No face detected!")
        return None

    return face

def get_embedding(face_tensor):
    """Converts a cropped face tensor into a FaceNet embedding."""
    face_tensor = face_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model(face_tensor).cpu().numpy()

    return embedding

def recognize_face(frame):
    """Recognizes a face in a given frame."""
    face = extract_face(frame)
    if face is None:
        return "No face detected"

    input_embedding = get_embedding(face)

    best_match = None
    best_score = -1

    for name, stored_embedding in known_faces.items():
        similarity = cosine_similarity(input_embedding, stored_embedding.reshape(1, -1))[0][0]
        print(f"Similarity with {name}: {similarity:.2f}")

        if similarity > best_score:
            best_score = similarity
            best_match = name

    if best_score > 0.35:  # Adjusted threshold for better accuracy
        return f"Recognized as {best_match} (Confidence: {best_score:.2f})"
    else:
        return "Face not recognized"

def train_faces():
    """Extracts and stores face embeddings from the dataset."""
    global known_faces
    known_faces = {}

    face_embeddings = {}

    for filename in os.listdir(dataset_path):
        img_path = os.path.join(dataset_path, filename)
        img = cv2.imread(img_path)

        if img is None:
            print(f"❌ Error loading {img_path}")
            continue

        face = extract_face(img)
        if face is not None:
            embedding = get_embedding(face)

            label = os.path.splitext(filename)[0]  # Extract name without extension
            if label not in face_embeddings:
                face_embeddings[label] = []

            face_embeddings[label].append(embedding)

    # Average the embeddings for each person
    for label, embeddings in face_embeddings.items():
        known_faces[label] = np.mean(embeddings, axis=0).reshape(1, -1)
        print(f"✅ Stored averaged embedding for {label} from {len(embeddings)} images")

    # Save updated embeddings
    with open(embeddings_path, "wb") as f:
        pickle.dump(known_faces, f)

    print("✅ Face embeddings stored successfully!")

def run_webcam():
    """Runs real-time face recognition using the webcam."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Could not open camera.")
        return

    prev_face = None
    cooldown_time = 2  # Cooldown in seconds
    last_detection_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to capture frame")
            break

        current_time = time.time()
        face = extract_face(frame)

        if face is not None:
            face_embedding = get_embedding(face)

            if prev_face is None or np.linalg.norm(prev_face - face_embedding) > 0.1:
                prev_face = face_embedding
                best_match = None
                best_similarity = -1

                for name, stored_embedding in known_faces.items():
                    similarity = cosine_similarity(face_embedding, stored_embedding)[0][0]

                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_match = name

                if best_similarity > 0.35:
                    result = f"✅ Recognized as {best_match} (Similarity: {best_similarity:.2f})"
                else:
                    result = "❌ Face Not Recognized"
            else:
                result = "🟡 Waiting for a different face..."

        else:
            result = "❌ No Face Detected"

        # Display result on the frame
        cv2.putText(frame, result, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

# Load stored embeddings if available
if os.path.exists(embeddings_path):
    with open(embeddings_path, "rb") as f:
        known_faces = pickle.load(f)

print("Stored Faces:", list(known_faces.keys()))

# Train the model if no embeddings are found
if not known_faces:
    print("🔄 Training face embeddings from dataset...")
    train_faces()

# Run the webcam for real-time recognition
if __name__ == "__main__":
    print("This script is intended to be imported, not run directly.")

def process_frame_for_recognition(frame):
    """Process a single frame and return annotated frame with recognition result."""
    face = extract_face(frame)
    user_details = {}  # Initialize user_details dictionary
    result = "❌ No Face Detected"  # Default message

    if face is not None:
        face_embedding = get_embedding(face)

        best_match = None
        best_similarity = -1
        for name, stored_embedding in known_faces.items():
            similarity = cosine_similarity(face_embedding, stored_embedding)[0][0]
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name

        if best_similarity > 0.35:
            result = f"✅ Recognized as {best_match} (Similarity: {best_similarity:.2f})"
            
            # Ensure user details are fetched correctly from user_info
            if best_match in user_info:
                result += (
                    f"\nFull Name: {user_details.get('Full_Name')}"
                    f"\nDOB: {user_details.get('DOB')}"
                    f"\nGender: {user_details.get('Gender')}"
                    f"\nNationality: {user_details.get('Nationality')}"
                    f"\nMarital Status: {user_details.get('Marital_Status')}"
                    f"\nAadhaar Number: {user_details.get('Aadhaar_number')}"
                    f"\nPAN Card Number: {user_details.get('PAN_Card_Number')}"
                    f"\nResidential Address: {user_details.get('Residential_Address')}"
                    f"\nOffice/Work Address: {user_details.get('Office/Work_Address')}"
                    f"\nMobile No.: {user_details.get('Mobile_No.')}"
                    f"\nAlternate Phone Number: {user_details.get('Alternate_Phone_Number')}"
                    f"\nEmail ID: {user_details.get('Email_ID')}"
                    f"\nAccount Number: {user_details.get('Account_Number')}"
                    f"\nType of Account: {user_details.get('Type_of_Account')}"
                    f"\nAccount Status: {user_details.get('Account_Status')}"
                    f"\nBranch Name: {user_details.get('Branch_Name')}"
                    f"\nCustomer ID: {user_details.get('Customer_ID')}"
                    f"\nIncome Details: {user_details.get('Income_Details')}"
                    f"\nOccupation/Employment Details: {user_details.get('Occupation/Employment_Details')}"
                    f"\nTax Status: {user_details.get('Tax_Status')}"
                    f"\nKYC Status: {user_details.get('KYC_Status')}"
                    f"\nRisk Profile: {user_details.get('Risk_Profile')}"
                    f"\nDebit Card Issued: {user_details.get('Debit_Card_Issued')}"
                    f"\nCredit Card Issued: {user_details.get('Credit_Card_Issued')}"
                    f"\nLoan Taken: {user_details.get('Loan_Taken')}"
                    f"\nUPI ID: {user_details.get('UPI_ID')}"
                )

                user_details = user_info[best_match]  # Fetch from user_info
                
            else:
                result += "\nUser info not available."
        else:
            result = "❌ Face Not Recognized"

    cv2.putText(frame, result, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    return frame, user_details  # Return frame and user details