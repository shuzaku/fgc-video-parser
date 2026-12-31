from yt_dlp import YoutubeDL
import os
import uuid
import time
import random

# Rate limiting: track last download time
_last_download_time = 0
_min_delay_seconds = 2  # Minimum delay between downloads to avoid rate limits

def download_youtube_video(video_url, max_retries=3, retry_delay=5):
    """
    Download a YouTube video with rate limiting and retry logic.
    
    Args:
        video_url: YouTube video URL
        max_retries: Maximum number of retry attempts (default: 3)
        retry_delay: Initial delay between retries in seconds (default: 5)
    
    Returns:
        Path to downloaded video file
    
    Raises:
        Exception: If download fails after all retries
    """
    global _last_download_time
    
    output_dir = "downloads"
    os.makedirs(output_dir, exist_ok=True)
    unique_id = str(uuid.uuid4())[:8]
    output_path = os.path.join(output_dir, f"{unique_id}.mp4")

    # Rate limiting: ensure minimum delay between downloads
    current_time = time.time()
    time_since_last = current_time - _last_download_time
    if time_since_last < _min_delay_seconds:
        sleep_time = _min_delay_seconds - time_since_last
        print(f"[INFO] Rate limiting: waiting {sleep_time:.2f} seconds before download...")
        time.sleep(sleep_time)
    
    # Configure yt-dlp with better options to avoid rate limits
    # Format: Use most permissive format selector - let yt-dlp choose the best available
    # YouTube is blocking many formats, so we use a very flexible selector
    ydl_opts = {
        'format': 'best',  # Most permissive - let yt-dlp choose best available format
        'outtmpl': output_path,
        'quiet': False,  # Set to False to see error messages
        'noplaylist': True,
        # Add user agent to appear more like a browser
        'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        # Don't restrict client - let yt-dlp try all available
        # Retry on network errors
        'retries': 3,
        'fragment_retries': 3,
        # Add small random delay
        'sleep_interval': random.uniform(1, 3),
        'max_sleep_interval': 5,
        # Try to bypass some restrictions
        'no_check_certificate': False,
        'prefer_insecure': False,
    }

    # Retry logic with exponential backoff
    last_exception = None
    for attempt in range(max_retries):
        try:
            with YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_url])
            
            # Update last download time on success
            _last_download_time = time.time()
            
            # Verify file was actually downloaded
            if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                return output_path
            else:
                raise Exception("Downloaded file is empty or doesn't exist")
                
        except Exception as e:
            last_exception = e
            error_msg = str(e).lower()
            
            # Check for rate limit indicators
            if any(keyword in error_msg for keyword in ['rate limit', '429', 'too many requests', 'blocked', 'unavailable']):
                if attempt < max_retries - 1:
                    # Exponential backoff with jitter
                    wait_time = retry_delay * (2 ** attempt) + random.uniform(0, 3)
                    print(f"[WARNING] Rate limit detected. Waiting {wait_time:.2f} seconds before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                else:
                    raise Exception(f"YouTube rate limit exceeded. Please wait before trying again. Error: {str(e)}")
            else:
                # For other errors, retry with delay
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    print(f"[WARNING] Download failed: {str(e)}. Retrying in {wait_time:.2f} seconds... (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                    continue
                else:
                    raise Exception(f"Failed to download video after {max_retries} attempts: {str(e)}")
    
    # Should never reach here, but just in case
    raise Exception(f"Download failed: {str(last_exception)}")