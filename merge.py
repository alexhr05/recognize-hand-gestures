"""
Merge several single-gesture Roboflow YOLO exports (zips/*.zip) into one
multi-class dataset in merged/.

Every zip becomes one class; the class name is the zip file name
(zips/hand_up.zip -> class "hand_up"). Class IDs are assigned in
alphabetical order of the zip names.

Run from anywhere:  python merge.py
Afterwards data.yaml and class_map.json are regenerated automatically.
"""
import json
import os
import shutil
import zipfile

from make_yaml import make_yaml

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ZIP_DIR = os.path.join(BASE_DIR, "zips")
OUTPUT = os.path.join(BASE_DIR, "merged")
TEMP = os.path.join(BASE_DIR, "temp_extract")
CLASS_MAP_FILE = os.path.join(BASE_DIR, "class_map.json")

SPLITS = ["train", "valid", "test"]


def find_dataset_root(folder):
    """Roboflow zips have train/ either at the top level or inside one wrapper folder."""
    if os.path.isdir(os.path.join(folder, "train")):
        return folder
    for entry in os.listdir(folder):
        candidate = os.path.join(folder, entry)
        if os.path.isdir(os.path.join(candidate, "train")):
            return candidate
    raise FileNotFoundError(f"No train/ folder found inside {folder}")


def process_split(root, split, class_id, class_name):
    """Copy one split of one gesture into merged/, rewriting every label to class_id.
    Returns (copied_images, copied_boxes, skipped_unlabeled_images)."""
    src_img_dir = os.path.join(root, split, "images")
    src_lbl_dir = os.path.join(root, split, "labels")
    if not os.path.isdir(src_img_dir):
        return 0, 0, 0

    dst_img_dir = os.path.join(OUTPUT, split, "images")
    dst_lbl_dir = os.path.join(OUTPUT, split, "labels")
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    images = boxes = skipped = 0
    for img in os.listdir(src_img_dir):
        stem = os.path.splitext(img)[0]
        src_lbl = os.path.join(src_lbl_dir, stem + ".txt")

        # An image without a label file is treated by YOLO as "no hand here".
        # Copying it would teach the model that hands are background, so skip it.
        if not os.path.isfile(src_lbl):
            skipped += 1
            continue

        new_lines = []
        with open(src_lbl, "r") as f:
            for line in f:
                parts = line.split()
                if not parts:  # blank line
                    continue
                parts[0] = str(class_id)
                new_lines.append(" ".join(parts) + "\n")

        # Prefix with the class name so files from different zips can never
        # overwrite each other (that would silently give images the wrong class).
        new_stem = f"{class_name}__{stem}"
        shutil.copy(os.path.join(src_img_dir, img),
                    os.path.join(dst_img_dir, new_stem + os.path.splitext(img)[1]))
        with open(os.path.join(dst_lbl_dir, new_stem + ".txt"), "w") as f:
            f.writelines(new_lines)

        images += 1
        boxes += len(new_lines)
    return images, boxes, skipped


def main():
    zip_files = sorted(f for f in os.listdir(ZIP_DIR) if f.lower().endswith(".zip"))
    if not zip_files:
        raise SystemExit(f"No .zip files found in {ZIP_DIR}")

    # Start from an empty merged/ folder. Without this, images from earlier
    # merges stay behind and end up in training without matching labels.
    if os.path.exists(OUTPUT):
        shutil.rmtree(OUTPUT)

    class_map = {}
    totals = {split: 0 for split in SPLITS}

    print("Extracting, remapping labels, and merging datasets...\n")

    for class_id, zip_file in enumerate(zip_files):
        class_name = os.path.splitext(zip_file)[0]
        class_map[class_id] = class_name
        print(f"Processing {zip_file} -> class {class_id} ({class_name})")

        if os.path.exists(TEMP):
            shutil.rmtree(TEMP)
        os.makedirs(TEMP)
        with zipfile.ZipFile(os.path.join(ZIP_DIR, zip_file), "r") as z:
            z.extractall(TEMP)

        root = find_dataset_root(TEMP)
        for split in SPLITS:
            images, boxes, skipped = process_split(root, split, class_id, class_name)
            if images or skipped:
                msg = f"    {split:5s}: {images} images, {boxes} boxes"
                if skipped:
                    msg += f"  (WARNING: skipped {skipped} images without a label file)"
                print(msg)
            totals[split] += images

    shutil.rmtree(TEMP, ignore_errors=True)

    with open(CLASS_MAP_FILE, "w") as f:
        json.dump(class_map, f, indent=4)

    make_yaml()

    print("\nMerge + label remap completed!")
    print("Images per split:", totals)
    print("Class map:", class_map)


if __name__ == "__main__":
    main()
