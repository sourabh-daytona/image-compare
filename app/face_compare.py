import cv2
import numpy as np
from insightface.app import FaceAnalysis

face_app = FaceAnalysis(name="buffalo_l")
face_app.prepare(ctx_id=0)

def compare_faces(img1_path: str, img2_path: str):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    faces1 = face_app.get(img1)
    faces2 = face_app.get(img2)

    if len(faces1) == 0 or len(faces2) == 0:
        raise ValueError("No face detected in one or both images")

    emb1 = faces1[0].normed_embedding
    emb2 = faces2[0].normed_embedding

    similarity = float(np.dot(emb1, emb2))

    return {
        "verified": similarity > 0.35,
        "similarity": similarity,
        "threshold": 0.35,
        "model": "InsightFace-buffalo_l"
    }

