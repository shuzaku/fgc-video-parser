from flask import Flask, request, jsonify
from downloader import download_youtube_video
from inference_batch import analyze_video as run_analysis
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

PORT = int(os.environ.get("PORT", 5000))
app = Flask(__name__)

@app.route('/analyze', methods=['POST'])
def handle_analyze_request():
    data = request.json
    video_url = data.get('video_url')
    if not video_url:
        return jsonify({"error": "No video_url provided"}), 400

    try:
        # Step 1: Download the video
        video_path = download_youtube_video(video_url)
    except Exception as e:
        return jsonify({"error": f"Failed to download video: {str(e)}"}), 500

    try:
        # Step 2: Run full video analysis pipeline
        results = run_analysis(video_path)
    except Exception as e:
        return jsonify({"error": f"Inference failed: {str(e)}"}), 500

    return jsonify({"results": results})

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=PORT)