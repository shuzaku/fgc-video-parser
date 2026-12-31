from inference_batch import load_results

try:
    results = load_results()
    print(f"Total results: {len(results)}")
except Exception as e:
    print(f"Error: {e}")
