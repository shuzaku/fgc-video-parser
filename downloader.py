from pytube import YouTube
import os
import base64

os.environ.get("YT_COOKIES_BASE64")

def write_cookies_file():
    cookies_base64 = os.environ.get("YT_COOKIES_BASE64")
    if not cookies_base64:
        raise ValueError("YT_COOKIES_BASE64 environment variable not set")

    cookies = base64.b64decode(cookies_base64)
    with open("cookies.txt", "wb") as f:
        f.write(cookies)
    print("[INFO] cookies.txt written")

def download_youtube_video(url, filename="video.mp4"):
    try:
        yt = YouTube(url)
        stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        if stream is None:
            raise Exception("No suitable MP4 stream found.")
        stream.download(filename=filename)
        print(f"[INFO] Video downloaded successfully as {filename}")
        return filename
    except Exception as e:
        raise RuntimeError(f"Failed to download video: {e}")