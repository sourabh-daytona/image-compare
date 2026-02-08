import os
import uuid
from fastapi import FastAPI, File, UploadFile, HTTPException
from app.face_compare import compare_faces

app = FastAPI(title="Face Image Compare API")

TEMP_DIR = "temp"
os.makedirs(TEMP_DIR, exist_ok=True)


def save_temp_file(upload_file: UploadFile) -> str:
    ext = upload_file.filename.split(".")[-1]
    file_path = f"{TEMP_DIR}/{uuid.uuid4()}.{ext}"

    with open(file_path, "wb") as f:
        f.write(upload_file.file.read())

    return file_path


@app.post("/compare")
def compare_images(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...)
):
    try:
        img1_path = save_temp_file(image1)
        img2_path = save_temp_file(image2)

        result = compare_faces(img1_path, img2_path)
        return result

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    finally:
        # cleanup
        for path in [locals().get("img1_path"), locals().get("img2_path")]:
            if path and os.path.exists(path):
                os.remove(path)

