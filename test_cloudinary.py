"""Test script to verify Cloudinary integration."""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check if Cloudinary credentials are set
cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
api_key = os.environ.get("CLOUDINARY_API_KEY")
api_secret = os.environ.get("CLOUDINARY_API_SECRET")
folder = os.environ.get("CLOUDINARY_FOLDER", "video-parser-crops")

print("=" * 60)
print("Cloudinary Configuration Test")
print("=" * 60)

if not cloud_name or not api_key or not api_secret:
    print("❌ ERROR: Cloudinary credentials not found!")
    print("\nPlease set the following environment variables:")
    print("  - CLOUDINARY_CLOUD_NAME")
    print("  - CLOUDINARY_API_KEY")
    print("  - CLOUDINARY_API_SECRET")
    print("\nYou can set them in a .env file or as environment variables.")
    exit(1)

print(f"✓ Cloud Name: {cloud_name}")
print(f"✓ API Key: {api_key[:10]}...")
print(f"✓ API Secret: {'*' * 20}")
print(f"✓ Folder: {folder}")
print()

# Try to import and configure Cloudinary
try:
    import cloudinary
    import cloudinary.uploader
    print("✓ Cloudinary package imported successfully")
except ImportError:
    print("❌ ERROR: Cloudinary package not installed!")
    print("Run: pip install cloudinary")
    exit(1)

# Configure Cloudinary
try:
    cloudinary.config(
        cloud_name=cloud_name,
        api_key=api_key,
        api_secret=api_secret
    )
    print("✓ Cloudinary configured successfully")
except Exception as e:
    print(f"❌ ERROR: Failed to configure Cloudinary: {e}")
    exit(1)

# Test upload with a simple test image
print("\n" + "=" * 60)
print("Testing Image Upload")
print("=" * 60)

# Create a simple test image file
try:
    from PIL import Image
    import io
    
    # Create a simple test image (100x100 red square)
    img = Image.new('RGB', (100, 100), color='red')
    test_image_path = "test_cloudinary_upload.jpg"
    img.save(test_image_path)
    print(f"✓ Created test image: {test_image_path}")
except Exception as e:
    print(f"⚠ WARNING: Could not create test image with PIL: {e}")
    print("Trying alternative method...")
    
    # Try using OpenCV if available
    try:
        import cv2
        import numpy as np
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :] = [0, 0, 255]  # Red color in BGR
        test_image_path = "test_cloudinary_upload.jpg"
        cv2.imwrite(test_image_path, img)
        print(f"✓ Created test image: {test_image_path}")
    except Exception as e2:
        print(f"❌ ERROR: Could not create test image: {e2}")
        exit(1)

# Upload test image
try:
    public_id = f"{folder}/test_upload" if folder else "test_upload"
    upload_options = {
        "resource_type": "image",
        "public_id": public_id,
        "overwrite": True
    }
    
    print(f"Uploading to Cloudinary...")
    print(f"  Public ID: {public_id}")
    
    result = cloudinary.uploader.upload(test_image_path, **upload_options)
    
    url = result.get("secure_url") or result.get("url")
    print(f"✓ Upload successful!")
    print(f"  URL: {url}")
    print(f"  Public ID: {result.get('public_id')}")
    print(f"  Format: {result.get('format')}")
    print(f"  Width: {result.get('width')}px")
    print(f"  Height: {result.get('height')}px")
    print(f"  Size: {result.get('bytes')} bytes")
    
    # Clean up test image
    try:
        os.remove(test_image_path)
        print(f"\n✓ Cleaned up test image file")
    except:
        pass
    
    print("\n" + "=" * 60)
    print("✅ Cloudinary integration test PASSED!")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ ERROR: Upload failed: {e}")
    print("\nCommon issues:")
    print("  - Invalid API credentials")
    print("  - Network connectivity issues")
    print("  - Cloudinary account limitations")
    
    # Clean up test image
    try:
        if os.path.exists(test_image_path):
            os.remove(test_image_path)
    except:
        pass
    
    exit(1)

