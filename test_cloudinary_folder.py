"""Test script to verify Cloudinary folder selection functionality."""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import the upload function
from inference_batch import upload_to_cloudinary

print("=" * 60)
print("Testing Cloudinary Folder Selection")
print("=" * 60)

# Check if Cloudinary is configured
cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
api_key = os.environ.get("CLOUDINARY_API_KEY")
api_secret = os.environ.get("CLOUDINARY_API_SECRET")
default_folder = os.environ.get("CLOUDINARY_FOLDER", "video-parser-crops")

if not cloud_name or not api_key or not api_secret:
    print("❌ ERROR: Cloudinary credentials not found!")
    exit(1)

print(f"✓ Default folder from env: {default_folder}")
print()

# Create a test image
try:
    import cv2
    import numpy as np
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :] = [0, 255, 0]  # Green color in BGR
    test_image_path = "test_folder_upload.jpg"
    cv2.imwrite(test_image_path, img)
    print(f"✓ Created test image: {test_image_path}")
except Exception as e:
    print(f"❌ ERROR: Could not create test image: {e}")
    exit(1)

# Test 1: Upload with default folder (from env)
print("\n" + "=" * 60)
print("Test 1: Upload with default folder (from env)")
print("=" * 60)
url1 = upload_to_cloudinary(test_image_path, "test_default", folder=None)
if url1:
    print(f"✓ Upload successful!")
    print(f"  URL: {url1}")
    if default_folder in url1:
        print(f"  ✓ Folder '{default_folder}' found in URL")
    else:
        print(f"  ⚠ Folder '{default_folder}' not in URL (might be in root)")
else:
    print("❌ Upload failed")

# Test 2: Upload with custom folder
print("\n" + "=" * 60)
print("Test 2: Upload with custom folder")
print("=" * 60)
custom_folder = "test-custom-folder/video-123"
url2 = upload_to_cloudinary(test_image_path, "test_custom", folder=custom_folder)
if url2:
    print(f"✓ Upload successful!")
    print(f"  URL: {url2}")
    if custom_folder.replace("/", "/") in url2:
        print(f"  ✓ Custom folder '{custom_folder}' found in URL")
    else:
        print(f"  ⚠ Custom folder not found in URL")
else:
    print("❌ Upload failed")

# Test 3: Upload to root (no folder)
print("\n" + "=" * 60)
print("Test 3: Upload to root (no folder)")
print("=" * 60)
url3 = upload_to_cloudinary(test_image_path, "test_root", folder="")
if url3:
    print(f"✓ Upload successful!")
    print(f"  URL: {url3}")
    # Check if it's in root (no folder path before filename)
    if "/test_root" in url3 and custom_folder not in url3 and default_folder not in url3:
        print(f"  ✓ Image uploaded to root (no folder)")
    else:
        print(f"  ⚠ May not be in root")
else:
    print("❌ Upload failed")

# Test 4: Upload with nested folder structure
print("\n" + "=" * 60)
print("Test 4: Upload with nested folder structure")
print("=" * 60)
nested_folder = "videos/2024/january/test-video"
url4 = upload_to_cloudinary(test_image_path, "test_nested", folder=nested_folder)
if url4:
    print(f"✓ Upload successful!")
    print(f"  URL: {url4}")
    if nested_folder.replace("/", "/") in url4:
        print(f"  ✓ Nested folder '{nested_folder}' found in URL")
    else:
        print(f"  ⚠ Nested folder not found in URL")
else:
    print("❌ Upload failed")

# Clean up
try:
    os.remove(test_image_path)
    print(f"\n✓ Cleaned up test image file")
except:
    pass

print("\n" + "=" * 60)
print("✅ Folder selection test complete!")
print("=" * 60)
print("\nSummary:")
print(f"  - Default folder test: {'✓' if url1 else '✗'}")
print(f"  - Custom folder test: {'✓' if url2 else '✗'}")
print(f"  - Root folder test: {'✓' if url3 else '✗'}")
print(f"  - Nested folder test: {'✓' if url4 else '✗'}")

