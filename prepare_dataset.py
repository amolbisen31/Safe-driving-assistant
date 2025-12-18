import cv2
import os

IMG_SIZE = 64
input_dir = "dataset"
output_dir = "processed_dataset"

classes = ["awake", "sleepy"]

print("🔄 Dataset preprocessing started...")

for cls in classes:
    input_path = os.path.join(input_dir, cls)
    output_path = os.path.join(output_dir, cls)

    if not os.path.exists(input_path):
        print(f"❌ Folder not found: {input_path}")
        continue

    os.makedirs(output_path, exist_ok=True)

    images = os.listdir(input_path)
    print(f"📂 Processing {cls} → {len(images)} images")

    for i, img_name in enumerate(images):
        try:
            img_path = os.path.join(input_path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"⚠️ Skipped unreadable image: {img_name}")
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            cv2.imwrite(os.path.join(output_path, img_name), img)

            if i % 200 == 0:
                print(f"   ✔ {i} images processed...")

        except Exception as e:
            print(f"❌ Error with {img_name}: {e}")

print("✅ Dataset preprocessing DONE")
