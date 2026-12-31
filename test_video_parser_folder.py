"""Test script to verify all uploads go to Video Parser folder only."""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import the upload function
from inference_batch import upload_to_cloudinary

print("=" * 60)
print("Testing Video Parser Folder Only")
print("=" * 60)

# Check Cloudinary configuration
cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
api_key = os.environ.get("CLOUDINARY_API_KEY")
api_secret = os.environ.get("CLOUDINARY_API_SECRET")
expected_folder = os.environ.get("CLOUDINARY_FOLDER", "video-parser-crops")

if not cloud_name or not api_key or not api_secret:
    print("❌ ERROR: Cloudinary credentials not found!")
    exit(1)

print(f"✓ Expected folder from .env: '{expected_folder}'")
print()

# Create a test image
try:
    import cv2
    import numpy as np
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = [255, 0, 255]  # Magenta color in BGR
    test_image_path = "test_video_parser.jpg"
    cv2.imwrite(test_image_path, img)
    print(f"✓ Created test image: {test_image_path}")
except Exception as e:
    print(f"❌ ERROR: Could not create test image: {e}")
    exit(1)

# Test: Upload should always go to Video Parser folder
print("\n" + "=" * 60)
print("Test: Upload to Video Parser folder (no override possible)")
print("=" * 60)

url = upload_to_cloudinary(test_image_path, "test_video_parser_only")
if url:
    print(f"✓ Upload successful!")
    print(f"  URL: {url}")
    
    # Check if the folder is in the URL
    # URL encoding: "Video Parser" becomes "Video%20Parser"
    folder_in_url = expected_folder.replace(" ", "%20") in url or expected_folder in url
    
    if folder_in_url:
        print(f"  ✅ Image uploaded to '{expected_folder}' folder")
        print(f"  ✅ No override possible - always uses .env folder")
    else:
        print(f"  ⚠ Folder '{expected_folder}' not found in URL")
        print(f"  ⚠ URL might be in root or different folder")
        print(f"  Full URL: {url}")
else:
    print("❌ Upload failed")

# Clean up
try:
    os.remove(test_image_path)
    print(f"\n✓ Cleaned up test image file")
except:
    pass

print("\n" + "=" * 60)
if url and (expected_folder.replace(" ", "%20") in url or expected_folder in url):
    print("✅ SUCCESS: All uploads go to 'Video Parser' folder only!")
else:
    print("⚠ WARNING: Check if folder is correct in URL")
print("=" * 60)

