from flask import Flask, render_template, request
import cv2
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)

# Load Haar Cascade file
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

@app.route("/", methods=["GET"])
def home():
    return render_template("upload.html", output_image=None, face_list=None)

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["file"]
    if not file:
        return "No file uploaded!", 400

    # Read file bytes
    image_bytes = file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = np.array(image)

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Create output folders
    output_folder = "static/output"
    faces_folder = "static/faces"

    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(faces_folder, exist_ok=True)

    # Save file name
    base_filename = os.path.splitext(file.filename)[0]

    # List of all extracted face image paths
    face_paths = []
    face_count = 1

    # Extract and save faces
    for (x, y, w, h) in faces:
        # Draw rectangle on main image
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # Crop face
        face_img = img[y:y+h, x:x+w]

        # File path for each face
        face_file_path = f"{faces_folder}/{base_filename}_face_{face_count}.jpg"
        cv2.imwrite(face_file_path, face_img)
        face_paths.append(face_file_path)

        face_count += 1

    # Save processed main image
    output_image_path = f"{output_folder}/{base_filename}_output.jpg"
    Image.fromarray(img).save(output_image_path)

    return render_template(
        "upload.html",
        output_image=output_image_path,
        face_list=face_paths
    )

if __name__ == "__main__":
    app.run(debug=True)
