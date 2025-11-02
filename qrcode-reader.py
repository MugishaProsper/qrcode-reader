import os
import cv2
import csv
import argparse
from pathlib import Path
from typing import List, Dict
from PIL import Image
import numpy as np
from pyzbar import pyzbar

def enhance_image(image: np.ndarray) -> List[np.ndarray]:
    """Apply preprocessing to improve QR detection"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    versions = [gray]

    # 1. CLAHE (contrast boost)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    versions.append(clahe.apply(gray))

    # 2. Otsu threshold
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    versions.append(thresh)

    # 3. Inverted
    versions.append(cv2.bitwise_not(gray))

    # 4. Sharpen
    blur = cv2.GaussianBlur(gray, (0,0), 3)
    sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
    versions.append(sharp)

    # 5. Morphological close
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    versions.append(closed)

    return versions

def decode_qr_codes(image: np.ndarray) -> List[Dict]:
    """Decode only QR codes from image"""
    enhanced = enhance_image(image)
    all_qr = []

    for proc in enhanced:
        decoded = pyzbar.decode(proc, symbols=[pyzbar.ZBarSymbol.QRCODE])
        for qr in decoded:
            data = qr.data.decode('utf-8', errors='ignore')
            x, y, w, h = qr.rect.left, qr.rect.top, qr.rect.width, qr.rect.height

            # Get corner points for rotated QR
            points = qr.polygon
            if len(points) < 3:
                points = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]

            all_qr.append({
                'data': data,
                'x': x, 'y': y, 'w': w, 'h': h,
                'points': points
            })

    # Deduplicate
    seen = set()
    unique = []
    for q in all_qr:
        key = (q['data'], q['x'], q['y'])
        if key not in seen:
            seen.add(key)
            unique.append(q)
    return unique

def draw_qr_boxes(image: np.ndarray, qr_list: List[Dict], output_path: str):
    """Draw QR codes with green boxes and text"""
    img = image.copy()
    for i, qr in enumerate(qr_list):
        # Draw polygon (handles rotation)
        pts = np.array(qr['points'], np.int32)
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

        # Label
        text = qr['data'][:40] + "..." if len(qr['data']) > 40 else qr['data']
        label = f"QR {i+1}: {text}"
        cv2.putText(img, label, (qr['x'], qr['y'] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imwrite(output_path, img)

def process_single_image(img_path: str, output_dir: str, draw: bool) -> List[Dict]:
    """Process one image"""
    try:
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError("Cannot load image")

        qr_codes = decode_qr_codes(image)
        records = []

        print(f"\n{Path(img_path).name}: {len(qr_codes)} QR code(s)")

        for i, qr in enumerate(qr_codes):
            record = {
                'filename': Path(img_path).name,
                'qr_index': i + 1,
                'data': qr['data'],
                'x': qr['x'], 'y': qr['y'],
                'width': qr['w'], 'height': qr['h']
            }
            records.append(record)
            print(f"  [QR{i+1}] {qr['data']}")

        if draw and qr_codes:
            out_path = os.path.join(output_dir, f"qr_{Path(img_path).name}")
            draw_qr_boxes(image, qr_codes, out_path)
            print(f"  Saved: {out_path}")

        if not qr_codes:
            records.append({
                'filename': Path(img_path).name,
                'qr_index': 0,
                'data': 'NO QR CODE',
                'x': '', 'y': '', 'width': '', 'height': ''
            })

        return records

    except Exception as e:
        print(f"Error: {img_path} -> {e}")
        return [{
            'filename': Path(img_path).name,
            'qr_index': 0,
            'data': f'ERROR: {e}',
            'x': '', 'y': '', 'width': '', 'height': ''
        }]

def main():
    parser = argparse.ArgumentParser(
        description="QR Code Reader - Windows",
        epilog="""
Examples:
  python read_qr.py image.jpg --draw
  python read_qr.py "C:\\QR Scans\\" -o results --csv qr_results.csv
        """
    )
    parser.add_argument("input", help="Image file or folder path")
    parser.add_argument("-o", "--output", default="qr_output", help="Output folder")
    parser.add_argument("--csv", default="qr_codes.csv", help="CSV file")
    parser.add_argument("--draw", action="store_true", help="Save images with QR boxes")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # Get image files
    if input_path.is_dir():
        images = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff"]:
            images.extend(input_path.glob(ext))
            images.extend(input_path.glob(ext.upper()))
    else:
        images = [input_path]

    if not images:
        print("No images found!")
        return

    all_records = []
    for img in images:
        records = process_single_image(str(img), str(output_dir), args.draw)
        all_records.extend(records)

    # Save CSV
    csv_path = Path(args.csv)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'filename', 'qr_index', 'data', 'x', 'y', 'width', 'height'
        ])
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nQR Reading Complete!")
    print(f"  CSV: {csv_path.resolve()}")
    if args.draw:
        print(f"  Images: {output_dir.resolve()}")

if __name__ == "__main__":
    main()