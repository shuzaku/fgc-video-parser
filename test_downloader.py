"""Test script for the downloader functionality"""
from downloader import download_youtube_video
import os

# Test with a short YouTube video (you can replace this with any short test video)
# Using a more recent short video that should work better
TEST_VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  # Test with a well-known video

print("[TEST] Testing YouTube video downloader...")
print(f"[TEST] Video URL: {TEST_VIDEO_URL}")

try:
    video_path = download_youtube_video(TEST_VIDEO_URL)
    print(f"[SUCCESS] Video downloaded successfully!")
    print(f"[SUCCESS] Path: {video_path}")
    
    # Check file size
    if os.path.exists(video_path):
        file_size = os.path.getsize(video_path)
        print(f"[SUCCESS] File size: {file_size / (1024*1024):.2f} MB")
    else:
        print("[ERROR] File does not exist after download")
        
except Exception as e:
    print(f"[ERROR] Download failed: {str(e)}")
    import traceback
    traceback.print_exc()

