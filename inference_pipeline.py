import os
import cv2
import uuid
import json
from inference import InferencePipeline
from dotenv import load_dotenv

load_dotenv()

# Config
VIDEO_PATH = "your_video.mp4"
OUTPUT_IMAGE_DIR = "output_images"
RESULTS_JSON_PATH = "inference_results.json"
FRAME_INTERVAL = 60

API_KEY = os.environ["ROBOFLOW_API_KEY"]
WORKSPACE = "street-fighter"
WORKFLOW_ID = "text-recognition-2"
OPENAI_KEY = os.environ["OPENAI_API_KEY"]

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_id = 0
    extracted = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % FRAME_INTERVAL == 0:
            timestamp = round(frame_id / fps)
            unique_id = str(uuid.uuid4())
            filename = f"frame_{timestamp:04d}_{unique_id}.jpg"
            filepath = os.path.join(OUTPUT_IMAGE_DIR, filename)
            cv2.imwrite(filepath, frame)

            extracted.append({
                "image_path": filepath,
                "timestamp_sec": timestamp,
                "image_id": unique_id
            })

        frame_id += 1

    cap.release()
    return extracted

def run_batched_inference(images_metadata):
    pipeline = InferencePipeline.init_with_workflow(
        api_key=API_KEY,
        workspace_name=WORKSPACE,
        workflow_id=WORKFLOW_ID,
        workflows_parameters={"openai_api_key": OPENAI_KEY}
    )

    print("[INFO] Starting batch inference...")

    image_paths = [img["image_path"] for img in images_metadata]
    raw_results = pipeline.infer(image_paths)

    results = []
    for result, meta in zip(raw_results, images_metadata):
        results.append({
            "timestamp_sec": meta["timestamp_sec"],
            "image_filename": os.path.basename(meta["image_path"]),
            "image_id": meta["image_id"],
            "output_image": None,  # Omit or process if you want
            "predictions": result.get("predictions"),
            "dynamic_crop": result.get("dynamic_crop"),
            "open_ai": result.get("open_ai")
        })

    print("[INFO] Batch inference completed.")
    return results

def save_results_to_json(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[INFO] Results saved to {path}")

if __name__ == "__main__":
    frames = extract_frames(VIDEO_PATH)
    if not frames:
        print("[ERROR] No frames extracted.")
    else:
        inference_results = run_batched_inference(frames)
        save_results_to_json(inference_results, RESULTS_JSON_PATH)
