import os
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# --- Configuration ---
INPUT_EXCEL = "Dataset_Image_URL_.xlsx"
SHEET_NAME = "Dataset"
OUTPUT_EXCEL = "Dataset_final_Results.xlsx"
IMAGES_FOLDER = "./03"       # Change to "./03/03" if images are inside a nested subfolder
START_FILENAME = "Amazon_1.jpg"
THRESHOLD = 50.0             # Minimum pixel similarity % to count as a match
MAX_WORKERS = 10             # Number of parallel downloads
TIMEOUT = 20                 # Seconds before a URL request times out

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def compare_pixels_full_res(img1, img2):
    """Compares RGB pixels directly without downscaling (upscales the smaller image if sizes differ)."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    if (h1, w1) != (h2, w2):
        target_w = max(w1, w2)
        target_h = max(h1, h2)
        if (h1, w1) != (target_h, target_w):
            img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        if (h2, w2) != (target_h, target_w):
            img2 = cv2.resize(img2, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    # Average absolute pixel difference across all RGB channels (0 = identical, 255 = opposite)
    mean_diff = np.mean(np.abs(img1.astype(np.float32) - img2.astype(np.float32)))
    similarity_pct = (1.0 - (mean_diff / 255.0)) * 100.0
    return round(float(similarity_pct), 2)


def compare_row(row):
    filename = str(row["Filename"]).strip()
    url = row["Source URL"]

    if pd.isna(url) or not str(url).strip():
        return None, False, "Missing URL"

    local_path = os.path.join(IMAGES_FOLDER, filename)
    if not os.path.exists(local_path):
        return None, False, "Missing Local File"

    try:
        # Load local image at full resolution (color)
        local_img = cv2.imread(local_path, cv2.IMREAD_COLOR)
        if local_img is None:
            return None, False, "Unreadable Local Image"

        # Download online image into memory at full resolution (color)
        response = requests.get(str(url).strip(), headers=HEADERS, timeout=TIMEOUT)
        response.raise_for_status()
        img_array = np.frombuffer(response.content, np.uint8)
        online_img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if online_img is None:
            return None, False, "Unreadable Online Image"

        similarity_pct = compare_pixels_full_res(local_img, online_img)
        is_match = similarity_pct >= THRESHOLD

        return similarity_pct, is_match, "OK"

    except requests.RequestException as e:
        return None, False, f"Download Error: {type(e).__name__}"
    except Exception as e:
        return None, False, f"Processing Error: {type(e).__name__}"


def main():
    df = pd.read_excel(INPUT_EXCEL, sheet_name=SHEET_NAME)

    matches = df.index[df["Filename"].str.strip() == START_FILENAME]
    if len(matches) == 0:
        raise ValueError(f"Could not find '{START_FILENAME}' in column 'Filename'.")
    df = df.loc[matches[0]:].copy()

    rows = [row for _, row in df.iterrows()]

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(
            tqdm(executor.map(compare_row, rows), total=len(rows), desc="Comparing Pixels")
        )

    df["Similarity (%)"] = [r[0] for r in results]
    df[f"Match (>={int(THRESHOLD)}%)"] = [r[1] for r in results]
    df["Status"] = [r[2] for r in results]

    df.to_excel(OUTPUT_EXCEL, index=False)
    print(f"\nDone! Results saved to {OUTPUT_EXCEL}")
    print(df["Status"].value_counts())


if __name__ == "__main__":
    main()