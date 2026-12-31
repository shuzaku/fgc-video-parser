import os
import cv2
import uuid
import json
import subprocess
import shutil
import base64
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from inference import InferencePipeline
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Cloudinary import (optional)
CLOUDINARY_AVAILABLE = False
try:
    import cloudinary  # type: ignore
    import cloudinary.uploader  # type: ignore
    CLOUDINARY_AVAILABLE = True
except ImportError:
    pass

# Roboflow API Configuration (from environment variables)
API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
WORKSPACE = os.environ.get("ROBOFLOW_WORKSPACE", "street-fighter")
WORKFLOW_ID = os.environ.get("ROBOFLOW_WORKFLOW_ID", "text-recognition-2")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")

# Cloudinary configuration (from environment variables)
CLOUDINARY_CLOUD_NAME = os.environ.get("CLOUDINARY_CLOUD_NAME")
CLOUDINARY_API_KEY = os.environ.get("CLOUDINARY_API_KEY")
CLOUDINARY_API_SECRET = os.environ.get("CLOUDINARY_API_SECRET")
CLOUDINARY_FOLDER = os.environ.get("CLOUDINARY_FOLDER", "video-parser-crops")  # Optional folder path

FRAME_INTERVAL = 60
OUTPUT_IMAGE_DIR = "output_images"
RESULTS_DIR = "results_dir"
CROPS_DIR = os.path.join(RESULTS_DIR, "crops")
RESULTS_JSON_PATH = os.path.join(RESULTS_DIR, "predictions.json")
RESULTS_JSONL_PATH = os.path.join(RESULTS_DIR, "aggregated_results.jsonl")

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def cleanup_directories():
    """Clear output_images and results_dir before a new analysis run."""
    print("[INFO] Cleaning up previous run data...")
    
    # Clean output_images directory
    if os.path.exists(OUTPUT_IMAGE_DIR):
        for filename in os.listdir(OUTPUT_IMAGE_DIR):
            file_path = os.path.join(OUTPUT_IMAGE_DIR, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"[WARNING] Failed to delete {file_path}: {e}")
    
    # Clean results_dir directory (including crops subdirectory)
    if os.path.exists(RESULTS_DIR):
        for filename in os.listdir(RESULTS_DIR):
            file_path = os.path.join(RESULTS_DIR, filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"[WARNING] Failed to delete {file_path}: {e}")
    
    # Ensure directories exist
    os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CROPS_DIR, exist_ok=True)
    print("[INFO] Cleanup complete.")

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
            timestamp_sec = round(frame_id / fps)
            unique_id = str(uuid.uuid4())
            filename = f"frame_{timestamp_sec:04d}_{unique_id}.jpg"
            filepath = os.path.join(OUTPUT_IMAGE_DIR, filename)
            cv2.imwrite(filepath, frame)
            extracted.append({
                "image_path": filepath,
                "timestamp_sec": timestamp_sec,
                "image_id": unique_id,
            })

        frame_id += 1

    cap.release()
    return extracted


def run_roboflow_inference_cli():
    """Run Roboflow inference using CLI to get predictions and crops."""
    print("[INFO] Running Roboflow inference CLI to get predictions and crops...")
    
    cmd = [
        "inference", "workflows", "process-images-directory",
        "--api-key", API_KEY,
        "--workspace_name", WORKSPACE,
        "--workflow_id", WORKFLOW_ID,
        "--input_directory", OUTPUT_IMAGE_DIR,
        "--output_dir", RESULTS_DIR,
        "--allow_override",
        "--aggregate",
        "--aggregation_format", "jsonl"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"[INFO] Roboflow inference complete. Results saved to {RESULTS_DIR}/")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Roboflow inference CLI failed: {e}")
        raise


def encode_image_to_base64(image_path):
    """Encode image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def extract_text_from_response(response_text):
    """Extract just the text content from OpenAI's verbose response."""
    if not response_text:
        return ""
    
    text = response_text.strip()
    
    # Remove common verbose prefixes
    prefixes_to_remove = [
        "The text in the image is",
        "The text in the image reads:",
        "The text in the image says",
        "The text reads:",
        "The text says:",
        "The text is:",
        "I can see the text:",
        "I can see:",
        "Text:",
        "The image contains the text:",
        "The image shows:",
    ]
    
    for prefix in prefixes_to_remove:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
            # Remove leading colon if present
            if text.startswith(":"):
                text = text[1:].strip()
            break
    
    # Remove quotes if the entire response is quoted
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    elif text.startswith("'") and text.endswith("'"):
        text = text[1:-1]
    
    # Remove trailing periods if they're part of the wrapper
    if text.endswith(".") and len(text) < 50:  # Only for short responses
        # Check if it's likely a wrapper period (not part of the actual text)
        text = text.rstrip(".")
    
    return text.strip()


def call_openai_vision_single(crop_data, client):
    """Call OpenAI Vision API for a single cropped image."""
    crop_path = crop_data['crop_path']
    
    if not os.path.exists(crop_path):
        return None
    
    try:
        base64_image = encode_image_to_base64(crop_path)
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # Using mini for cost efficiency, can change to gpt-4o if needed
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract and return ONLY the text visible in this image. Return just the text, nothing else. If there is no text, return an empty string."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=150
        )
        
        raw_output = response.choices[0].message.content
        # Extract just the text content
        clean_text = extract_text_from_response(raw_output)
        
        return {
            'crop_index': crop_data['crop_index'],
            'frame_index': crop_data['frame_index'],
            'output': clean_text,
            'classes': None
        }
    except Exception as e:
        print(f"[ERROR] OpenAI call failed for {crop_path}: {e}")
        return None


def batch_openai_calls(all_cropped_images, max_workers=10):
    """Process OpenAI calls in parallel (one request per image, but many in parallel)."""
    print(f"[INFO] Processing {len(all_cropped_images)} cropped images in parallel (max {max_workers} workers)...")
    
    client = OpenAI(api_key=OPENAI_KEY)
    all_results = []
    
    # Process all images in parallel (each gets its own API call)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_crop = {
            executor.submit(call_openai_vision_single, crop_data, client): crop_data 
            for crop_data in all_cropped_images
        }
        
        completed = 0
        for future in as_completed(future_to_crop):
            crop_data = future_to_crop[future]
            try:
                result = future.result()
                if result:
                    all_results.append(result)
                completed += 1
                if completed % 10 == 0:
                    print(f"[INFO] Completed {completed}/{len(all_cropped_images)} OpenAI calls...")
            except Exception as e:
                print(f"[ERROR] Processing failed for crop {crop_data.get('crop_path', 'unknown')}: {e}")
    
    print(f"[INFO] OpenAI parallel processing complete. Got {len(all_results)} results.")
    return all_results


def upload_to_cloudinary(image_path, public_id):
    """Upload an image to Cloudinary and return the URL.
    
    Args:
        image_path: Path to the image file
        public_id: Public ID for the image (without folder)
    
    Returns:
        Cloudinary URL or None if upload fails
    """
    if not CLOUDINARY_AVAILABLE:
        return None
    
    if not all([CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET]):
        return None
    
    try:
        # Configure Cloudinary if not already configured
        if not hasattr(cloudinary, '_config_initialized'):
            cloudinary.config(
                cloud_name=CLOUDINARY_CLOUD_NAME,
                api_key=CLOUDINARY_API_KEY,
                api_secret=CLOUDINARY_API_SECRET
            )
            cloudinary._config_initialized = True
        
        # Always use the folder from environment variable
        cloudinary_folder = CLOUDINARY_FOLDER
        
        # Upload with folder path if specified
        upload_options = {
            "resource_type": "image",
            "public_id": f"{cloudinary_folder}/{public_id}" if cloudinary_folder else public_id,
            "overwrite": True
        }
        
        result = cloudinary.uploader.upload(image_path, **upload_options)
        return result.get("secure_url") or result.get("url")
    except Exception as e:
        print(f"[WARNING] Failed to upload {image_path} to Cloudinary: {e}")
        return None


def organize_crops_and_create_lookup(cropped_images):
    """Copy all crops to a single folder, upload to Cloudinary, and create lookup.
    
    Args:
        cropped_images: List of crop data dictionaries
    
    Returns:
        Dictionary mapping (frame_index, crop_index) to crop info
    """
    os.makedirs(CROPS_DIR, exist_ok=True)
    
    # Check if Cloudinary is configured
    use_cloudinary = (
        CLOUDINARY_AVAILABLE and 
        all([CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET])
    )
    
    # Always use the folder from environment variable
    folder_to_use = CLOUDINARY_FOLDER
    
    if use_cloudinary:
        folder_display = folder_to_use if folder_to_use else "root"
        print(f"[INFO] Cloudinary configured. Uploading crops to cloud folder: {folder_display}")
    else:
        print(f"[INFO] Cloudinary not configured. Storing crops locally in {CROPS_DIR}")
    
    crop_lookup = {}  # (frame_index, crop_index) -> {"filename": str, "url": str or None}
    crop_counter = 0
    
    for crop_data in cropped_images:
        source_path = crop_data['crop_path']
        frame_idx = crop_data['frame_index']
        crop_idx = crop_data['crop_index']
        
        if os.path.exists(source_path):
            # Create a clear filename: crop_<frame_idx>_<crop_idx>_<counter>.jpg
            crop_filename = f"crop_{frame_idx:04d}_{crop_idx}_{crop_counter:04d}.jpg"
            dest_path = os.path.join(CROPS_DIR, crop_filename)
            
            # Copy the crop to the organized folder (keep local copy)
            try:
                shutil.copy2(source_path, dest_path)
                
                # Upload to Cloudinary if configured
                cloudinary_url = None
                if use_cloudinary:
                    public_id = crop_filename.replace(".jpg", "")  # Remove extension for Cloudinary
                    cloudinary_url = upload_to_cloudinary(dest_path, public_id)
                    if cloudinary_url:
                        print(f"[INFO] Uploaded {crop_filename} to Cloudinary")
                
                crop_lookup[(frame_idx, crop_idx)] = {
                    "filename": crop_filename,
                    "url": cloudinary_url
                }
                crop_counter += 1
            except Exception as e:
                print(f"[WARNING] Failed to process crop {source_path}: {e}")
    
    uploaded_count = sum(1 for v in crop_lookup.values() if v.get("url"))
    print(f"[INFO] Organized {len(crop_lookup)} crops")
    if use_cloudinary:
        print(f"[INFO] Uploaded {uploaded_count}/{len(crop_lookup)} crops to Cloudinary")
    return crop_lookup


def merge_results(roboflow_results, images_metadata, openai_results, crop_lookup):
    """Merge Roboflow predictions with OpenAI OCR results and crop filenames."""
    # Create a lookup for OpenAI results by frame and crop index
    openai_lookup = {}
    for result in openai_results:
        key = (result['frame_index'], result['crop_index'])
        if key not in openai_lookup:
            openai_lookup[key] = []
        openai_lookup[key].append({
            "output": result['output'],
            "classes": result['classes']
        })
    
    all_predictions = []
    
    for i, (rf_result, meta) in enumerate(zip(roboflow_results, images_metadata)):
        frame_filename = os.path.basename(meta["image_path"])
        timestamp_sec = meta["timestamp_sec"]
        
        # Get predictions from Roboflow
        rf_predictions = rf_result.get("predictions", {}).get("predictions", [])
        
        # Get number of crops for this frame
        num_crops = len([k for k in crop_lookup.keys() if k[0] == i])
        
        # Match each prediction with its crop and OCR result
        # Usually there's one crop per prediction, but handle edge cases
        for pred_idx, prediction in enumerate(rf_predictions):
            # Try to match crop by index (most common case: one crop per prediction)
            crop_idx = pred_idx
            crop_key = (i, crop_idx)
            
            # If no crop found at this index, try to find any available crop for this frame
            if crop_key not in crop_lookup and num_crops > 0:
                # Find first available crop for this frame
                for test_crop_idx in range(num_crops):
                    test_key = (i, test_crop_idx)
                    if test_key in crop_lookup:
                        crop_key = test_key
                        break
            
            # Get crop info (filename and URL)
            crop_info = crop_lookup.get(crop_key, None)
            crop_filename = crop_info.get("filename") if crop_info else None
            crop_url = crop_info.get("url") if crop_info else None
            
            # Get OCR text
            ocr_text = ""
            if crop_key in openai_lookup:
                ocr_results = openai_lookup[crop_key]
                if ocr_results:
                    ocr_text = ocr_results[0].get("output", "").strip()
            
            # Create prediction entry
            # Use Cloudinary URL as primary reference, fall back to local filename if no URL
            pred_entry = {
                "frame": frame_filename,
                "timestamp_sec": timestamp_sec,
                "class": prediction.get("class", ""),
                "confidence": prediction.get("confidence", 0.0),
                "bbox": {
                    "x": prediction.get("x", 0),
                    "y": prediction.get("y", 0),
                    "width": prediction.get("width", 0),
                    "height": prediction.get("height", 0)
                },
                "ocr_text": ocr_text,
                "crop_image": crop_url if crop_url else (crop_filename if crop_filename else None)  # Primary: Cloudinary URL, fallback: local filename
            }
            
            all_predictions.append(pred_entry)
    
    return all_predictions

def extract_cropped_images_from_files(images_metadata):
    """Extract cropped images from Roboflow output directory structure."""
    all_cropped_images = []
    
    for frame_idx, meta in enumerate(images_metadata):
        # Roboflow saves results in: results_dir/frame_XXX/image_id.jpg/dynamic_crop/
        image_filename = os.path.basename(meta["image_path"])
        frame_result_dir = os.path.join(RESULTS_DIR, image_filename)
        
        if os.path.exists(frame_result_dir):
            dynamic_crop_dir = os.path.join(frame_result_dir, "dynamic_crop")
            if os.path.exists(dynamic_crop_dir):
                # Get all crop files (0.jpg, 1.jpg, etc.)
                crop_files = sorted([f for f in os.listdir(dynamic_crop_dir) if f.endswith('.jpg')])
                for crop_idx, crop_file in enumerate(crop_files):
                    crop_path = os.path.join(dynamic_crop_dir, crop_file)
                    all_cropped_images.append({
                        'crop_path': crop_path,
                        'frame_index': frame_idx,
                        'crop_index': crop_idx,
                        'frame_meta': meta
                    })
    
    print(f"[INFO] Extracted {len(all_cropped_images)} cropped images for OpenAI processing.")
    return all_cropped_images


def extract_cropped_images_from_results(roboflow_results, images_metadata):
    """Extract cropped images from Roboflow results (fallback if files don't exist)."""
    all_cropped_images = []
    CROP_DIR = os.path.join(RESULTS_DIR, "crops")
    os.makedirs(CROP_DIR, exist_ok=True)
    
    for frame_idx, (rf_result, meta) in enumerate(zip(roboflow_results, images_metadata)):
        dynamic_crops = rf_result.get("dynamic_crop", [])
        
        for crop_idx, crop_data in enumerate(dynamic_crops):
            crop_path = None
            
            if isinstance(crop_data, str):
                if os.path.exists(crop_data):
                    crop_path = crop_data
                elif crop_data.startswith("data:image"):
                    # Base64 encoded - save it
                    base64_data = crop_data.split(",")[1]
                    crop_filename = f"frame_{frame_idx}_crop_{crop_idx}.jpg"
                    crop_path = os.path.join(CROP_DIR, crop_filename)
                    with open(crop_path, "wb") as f:
                        f.write(base64.b64decode(base64_data))
            elif isinstance(crop_data, dict):
                crop_path = crop_data.get("path") or crop_data.get("file_path")
            
            if crop_path and os.path.exists(crop_path):
                all_cropped_images.append({
                    'crop_path': crop_path,
                    'frame_index': frame_idx,
                    'crop_index': crop_idx,
                    'frame_meta': meta
                })
    
    return all_cropped_images


def save_results_to_json(predictions, path):
    """Save predictions to JSON format, filtering to only include predictions with OCR text."""
    # Filter to only include predictions with non-empty OCR text
    filtered_predictions = [
        pred for pred in predictions 
        if pred.get("ocr_text") and pred.get("ocr_text").strip()
    ]
    
    output = {
        "total_predictions": len(filtered_predictions),
        "predictions": filtered_predictions
    }
    
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    
    filtered_count = len(predictions) - len(filtered_predictions)
    if filtered_count > 0:
        print(f"[INFO] Results saved to {path} ({filtered_count} predictions without OCR text filtered out)")
    else:
        print(f"[INFO] Results saved to {path}")


def get_video_duration(video_path):
    """Get video duration in seconds."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else None
    
    cap.release()
    return duration


def analyze_video(video_path):
    """Analyze a video and extract predictions with OCR.
    
    Args:
        video_path: Path to the video file
    
    Returns:
        List of prediction dictionaries
    """
    # Get video duration
    video_duration = get_video_duration(video_path)
    if video_duration:
        print(f"[INFO] Video duration: {video_duration:.2f} seconds ({video_duration/60:.2f} minutes)")
    
    # Start timing
    start_time = time.time()
    
    # Clean up previous run data before starting new analysis
    cleanup_directories()
    
    print(f"[INFO] Extracting frames from video: {video_path}")
    frame_extract_start = time.time()
    frames_metadata = extract_frames(video_path)
    frame_extract_time = time.time() - frame_extract_start
    print(f"[INFO] Frame extraction took {frame_extract_time:.2f} seconds")
    
    if not frames_metadata:
        print("[ERROR] No frames extracted from video.")
        return []
    
    # Step 1: Run Roboflow inference using CLI (this will create crop files)
    roboflow_start = time.time()
    run_roboflow_inference_cli()
    roboflow_time = time.time() - roboflow_start
    print(f"[INFO] Roboflow inference took {roboflow_time:.2f} seconds")
    
    # Step 2: Load Roboflow results from JSONL
    if not os.path.exists(RESULTS_JSONL_PATH):
        raise FileNotFoundError(f"{RESULTS_JSONL_PATH} not found. Did inference run successfully?")
    
    roboflow_results = []
    with open(RESULTS_JSONL_PATH, "r") as f:
        for line in f:
            data = json.loads(line)
            roboflow_results.append(data)
    
    # Step 3: Extract cropped images from file structure
    cropped_images = extract_cropped_images_from_files(frames_metadata)
    
    # Step 4: Organize crops into a single folder and create lookup
    crop_lookup = organize_crops_and_create_lookup(cropped_images)
    
    # Step 5: Batch OpenAI calls (parallel processing)
    if cropped_images:
        openai_start = time.time()
        openai_results = batch_openai_calls(cropped_images, max_workers=10)
        openai_time = time.time() - openai_start
        print(f"[INFO] OpenAI processing took {openai_time:.2f} seconds")
    else:
        print("[WARNING] No cropped images found for OpenAI processing.")
        openai_results = []
    
    # Step 6: Merge results into structured format
    predictions = merge_results(roboflow_results, frames_metadata, openai_results, crop_lookup)
    
    # Step 7: Save results to JSON (will filter to only predictions with OCR text)
    save_results_to_json(predictions, RESULTS_JSON_PATH)
    
    # Count predictions with OCR text for summary
    predictions_with_ocr = [p for p in predictions if p.get("ocr_text") and p.get("ocr_text").strip()]
    
    # Calculate total time
    total_time = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"[INFO] Analysis complete!")
    print(f"[INFO] Found {len(predictions)} total predictions.")
    print(f"[INFO] {len(predictions_with_ocr)} predictions with OCR text saved to JSON.")
    print(f"[INFO] Crops saved to: {CROPS_DIR}")
    print(f"[INFO] Results saved to: {RESULTS_JSON_PATH}")
    if video_duration:
        print(f"[INFO] Video duration: {video_duration:.2f} seconds ({video_duration/60:.2f} minutes)")
    print(f"[INFO] Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    if video_duration:
        print(f"[INFO] Processing speed: {total_time/video_duration:.2f}x real-time")
    print(f"{'='*60}\n")
    
    return predictions


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference_batch.py path/to/video.mp4")
        exit(1)

    video_file = sys.argv[1]
    results = analyze_video(video_file)
    print(json.dumps(results, indent=2))
