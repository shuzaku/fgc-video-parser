from inference import InferencePipeline
import cv2
import os
import json
from dotenv import load_dotenv

load_dotenv()

# Constants
OUTPUT_IMAGE_DIR = "output_images"
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)

API_KEY = os.environ["ROBOFLOW_API_KEY"]
WORKSPACE = "street-fighter"
WORKFLOW_ID = "text-recognition-2"
OPENAI_KEY = os.environ["OPENAI_API_KEY"]

all_results = []
frame_counter = 0
frame_skip_interval = 60  # Analyze every 60th frame

def deep_sanitize(obj):
    """Remove non-serializable objects."""
    if isinstance(obj, dict):
        return {k: deep_sanitize(v) for k, v in obj.items() if k != "output_image"}
    elif isinstance(obj, list):
        return [deep_sanitize(i) for i in obj]
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        return str(obj)

def my_sink(result, video_frame):
    global frame_counter

    if frame_counter % frame_skip_interval == 0:
        try:
            timestamp_sec = round(video_frame.frame_id / video_frame.fps)
        except Exception as e:
            print(f"[ERROR] Failed to calculate timestamp: {e}")
            return

        print(f"[INFO] Processing frame {video_frame.frame_id} at {timestamp_sec}s")

        image_filename = None
        try:
            output_image = result.get("output_image")
            if output_image and hasattr(output_image, "numpy_image"):
                image = output_image.numpy_image
                image_filename = f"frame_{timestamp_sec:04d}.jpg"
                image_path = os.path.join(OUTPUT_IMAGE_DIR, image_filename)
                cv2.imwrite(image_path, image)
                print(f"[INFO] Saved output image to {image_path}")
        except Exception as e:
            print(f"[WARN] Could not save output image: {e}")

        cleaned_result = deep_sanitize(result)
        cleaned_result["timestamp_sec"] = timestamp_sec
        if image_filename:
            cleaned_result["image_filename"] = image_filename

        all_results.append(cleaned_result)

    frame_counter += 1

def run_inference_on_video(video_path):
    print(f"[INFO] Starting inference on: {video_path}")

    pipeline = InferencePipeline.init_with_workflow(
        api_key=API_KEY,
        workspace_name=WORKSPACE,
        workflow_id=WORKFLOW_ID,
        video_reference=video_path,
        max_fps=1,
        on_prediction=my_sink,
        workflows_parameters={
            "openai_api_key": OPENAI_KEY
        }
    )

    pipeline.start()
    pipeline.join()

    print("[INFO] Inference completed.")
    save_results_to_json()
    return all_results

def save_results_to_json(path="inference_results.json"):
    with open(path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[INFO] Saved results to {path}")
