import os
import json
import random
import math
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from tqdm import tqdm

# --- CONFIG ---
# Ensure these paths are correct for your environment
INPUT_JSON = "/content/train.json"            # COCO-style annotations
INPUT_IMG_DIR = "/content/train/train"        # Folder with original images
OUTPUT_IMG_DIR = "/content/augmented_final2777777"   # Augmented images (for training)
OUTPUT_VIS_DIR = "/content/augmented_visualization2777777" # Visualized images (to verify boxes)
AUG_JSON = "/content/augmented2777777.json"          # Output JSON with all annotations

# --- Augmentation Controls ---
NUM_QUADRANT_ZOOM_IN = 2  # Generate 2 zoomed-in quadrant images
NUM_CENTRE_ZOOM = 2       # Generate 2 zoomed-in central strip images
NUM_ROTATE = 1            # Generate 1 rotated image
NUM_ZOOM_OUT = 1          # Generate 1 zoomed-out image
NUM_BOKEH = 2             # Generate 2 random bokeh images
GAUSSIAN_BLUR_PROB = 0.5  # 50% chance to apply Gaussian blur to one version

# --- Setup Directories ---
os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)

# --- Helper Functions ---
def load_data(json_file):
    """Loads COCO-style JSON data."""
    with open(json_file, "r") as f:
        data = json.load(f)
    category_map = {cat["id"]: cat["name"] for cat in data["categories"]}
    return data, category_map

def visualize(image, bboxes, save_path):
    """Draws bounding boxes on an image and saves it."""
    draw = ImageDraw.Draw(image)
    for obj in bboxes:
        x1, y1, x2, y2 = obj['bbox']
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1 + 5, y1 + 5), obj['class'], fill="yellow")
    image.save(save_path)

# --- AUGMENTATION FUNCTIONS ---

def zoom_in_quadrant(image, bboxes):
    """
    Zooms into a random quadrant of the image.
    Discards boxes if less than 25% of their area is visible.
    """
    img_w, img_h = image.size
    half_w, half_h = img_w / 2, img_h / 2
    qtr_w, qtr_h = img_w / 4, img_h / 4
    three_qtr_w, three_qtr_h = img_w * 3 / 4, img_h * 3 / 4

    quadrants = [
        (0, 0, half_w, half_h),                        # Top-Left
        (half_w, 0, img_w, half_h),                    # Top-Right
        (0, half_h, half_w, img_h),                    # Bottom-Left
        (half_w, half_h, img_w, img_h),                # Bottom-Right
        (qtr_w, qtr_h, three_qtr_w, three_qtr_h)     # Center
    ]
    crop_box = random.choice(quadrants)
    qx1, qy1, qx2, qy2 = crop_box

    cropped = image.crop((int(qx1), int(qy1), int(qx2), int(qy2)))
    resized = cropped.resize((img_w, img_h), Image.LANCZOS)

    new_bboxes = []
    scale_factor = img_w / (qx2 - qx1)
    for obj in bboxes:
        x1, y1, x2, y2 = obj['bbox']
        original_area = (x2 - x1) * (y2 - y1)

        inter_x1, inter_y1 = max(x1, qx1), max(y1, qy1)
        inter_x2, inter_y2 = min(x2, qx2), min(y2, qy2)
        intersection_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

        if original_area > 0 and (intersection_area / original_area) < 0.25:
            continue

        x1n = (x1 - qx1) * scale_factor
        y1n = (y1 - qy1) * scale_factor
        x2n = (x2 - qx1) * scale_factor
        y2n = (y2 - qy1) * scale_factor

        x1n, y1n = max(0, x1n), max(0, y1n)
        x2n, y2n = min(img_w, x2n), min(img_h, y2n)

        if x2n > x1n and y2n > y1n:
            new_bboxes.append({'class': obj['class'], 'bbox': [x1n, y1n, x2n, y2n]})

    return resized, new_bboxes

def zoom_centre(image, bboxes):
    """
    Zooms into a central region. The region spans half the image
    on one axis and the central half on the other, chosen randomly.
    Discards boxes if less than 25% of their area is visible.
    """
    img_w, img_h = image.size

    regions = [
        (img_w / 4, 0, img_w * 3 / 4, img_h / 2),           # Vertical strip, top half
        (img_w / 4, img_h / 2, img_w * 3 / 4, img_h),      # Vertical strip, bottom half
        (0, img_h / 4, img_w / 2, img_h * 3 / 4),           # Horizontal strip, left half
        (img_w / 2, img_h / 4, img_w, img_h * 3 / 4)       # Horizontal strip, right half
    ]
    crop_box = random.choice(regions)
    qx1, qy1, qx2, qy2 = crop_box

    cropped = image.crop((int(qx1), int(qy1), int(qx2), int(qy2)))
    resized = cropped.resize((img_w, img_h), Image.LANCZOS)

    new_bboxes = []
    scale_x = img_w / (qx2 - qx1)
    scale_y = img_h / (qy2 - qy1)

    for obj in bboxes:
        x1, y1, x2, y2 = obj['bbox']
        original_area = (x2 - x1) * (y2 - y1)

        inter_x1, inter_y1 = max(x1, qx1), max(y1, qy1)
        inter_x2, inter_y2 = min(x2, qx2), min(y2, qy2)
        intersection_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

        if original_area > 0 and (intersection_area / original_area) < 0.25:
            continue
        
        x1n = (x1 - qx1) * scale_x
        y1n = (y1 - qy1) * scale_y
        x2n = (x2 - qx1) * scale_x
        y2n = (y2 - qy1) * scale_y

        x1n, y1n = max(0, x1n), max(0, y1n)
        x2n, y2n = min(img_w, x2n), min(img_h, y2n)

        if x2n > x1n and y2n > y1n:
            new_bboxes.append({'class': obj['class'], 'bbox': [x1n, y1n, x2n, y2n]})

    return resized, new_bboxes

def zoom_out(image, bboxes, zoom_range=(0.5, 0.8)):
    """Zooms out by placing the image on a black canvas."""
    img_w, img_h = image.size
    zoom_factor = random.uniform(*zoom_range)
    new_w, new_h = int(img_w * zoom_factor), int(img_h * zoom_factor)

    resized = image.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (img_w, img_h), (0, 0, 0))
    x_offset = random.randint(0, img_w - new_w)
    y_offset = random.randint(0, img_h - new_h)
    canvas.paste(resized, (x_offset, y_offset))

    new_bboxes = [
        {
            'class': obj['class'],
            'bbox': [
                obj['bbox'][0] * zoom_factor + x_offset,
                obj['bbox'][1] * zoom_factor + y_offset,
                obj['bbox'][2] * zoom_factor + x_offset,
                obj['bbox'][3] * zoom_factor + y_offset
            ]
        } for obj in bboxes
    ]
    return canvas, new_bboxes

def rotate_image(image, bboxes, angle_range=(-20, 20)):
    """Rotates the image and transforms bounding boxes."""
    img_w, img_h = image.size
    center_x, center_y = img_w / 2, img_h / 2
    angle = random.uniform(*angle_range)
    
    rotated_img = image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(0,0,0))
    rad_angle = -math.radians(angle)

    new_bboxes = []
    for obj in bboxes:
        x1, y1, x2, y2 = obj['bbox']
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        rotated_corners = []
        for x, y in corners:
            x_trans, y_trans = x - center_x, y - center_y
            x_rot = x_trans * math.cos(rad_angle) - y_trans * math.sin(rad_angle)
            y_rot = x_trans * math.sin(rad_angle) + y_trans * math.cos(rad_angle)
            rotated_corners.append((x_rot + center_x, y_rot + center_y))
        
        min_x = max(0, min(c[0] for c in rotated_corners))
        min_y = max(0, min(c[1] for c in rotated_corners))
        max_x = min(img_w, max(c[0] for c in rotated_corners))
        max_y = min(img_h, max(c[1] for c in rotated_corners))

        if max_x > min_x and max_y > min_y:
            new_bboxes.append({'class': obj['class'], 'bbox': [min_x, min_y, max_x, max_y]})

    return rotated_img, new_bboxes

def add_bokeh(image, bboxes):
    """Adds a light, scattered bokeh effect. Bboxes are unchanged."""
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    light_colors = [
        (255, 255, 220), # Light Yellow
        (220, 240, 255), # Light Blue
        (255, 220, 240), # Light Pink
        (230, 255, 230), # Light Green
    ]

    for _ in range(random.randint(70, 150)):
        x, y = random.randint(0, image.width), random.randint(0, image.height)
        radius = random.randint(10, 70)
        alpha = random.randint(80, 150)
        
        base_color = random.choice(light_colors)
        color = (*base_color, alpha)
        
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=random.uniform(3, 8)))
    bokeh_img = Image.alpha_composite(image.convert('RGBA'), overlay)
    return bokeh_img.convert('RGB'), bboxes

def gaussian_blur(image, bboxes):
    """Applies Gaussian blur. Bboxes are unchanged."""
    return image.filter(ImageFilter.GaussianBlur(radius=random.uniform(1, 3))), bboxes

def sharpen_image(image, bboxes):
    """Applies a sharpen filter. Bboxes are unchanged."""
    sharp_enhancer = ImageEnhance.Sharpness(image)
    # Factor > 1.0 enhances sharpness. 2.0 is a common value for a noticeable effect.
    sharpened_image = sharp_enhancer.enhance(random.uniform(1.5, 2.5))
    return sharpened_image, bboxes

def fade_color(image, bboxes):
    """Fades the color saturation. Bboxes are unchanged."""
    color_enhancer = ImageEnhance.Color(image)
    # Factor < 1.0 reduces color. 0.0 is grayscale.
    faded_image = color_enhancer.enhance(random.uniform(0.3, 0.7))
    return faded_image, bboxes

# --- MAIN AUGMENTATION PIPELINE ---
def augment_all():
    data, category_map = load_data(INPUT_JSON)
    name_to_id_map = {v: k for k, v in category_map.items()}

    new_images, new_annotations = [], []
    next_img_id = max((img["id"] for img in data["images"]), default=0) + 1
    next_ann_id = max((ann["id"] for ann in data["annotations"]), default=0) + 1

    for img_info in tqdm(data["images"], desc="Augmenting Images"):
        img_path = os.path.join(INPUT_IMG_DIR, img_info["file_name"])
        if not os.path.exists(img_path):
            print(f"Warning: Image not found, skipping: {img_path}")
            continue

        original_img = Image.open(img_path).convert("RGB")
        img_w, img_h = original_img.size
        anns = [ann for ann in data["annotations"] if ann["image_id"] == img_info["id"]]
        original_bboxes = [{
            "class": category_map[ann["category_id"]],
            "bbox": [ann["bbox"][0], ann["bbox"][1], 
                     ann["bbox"][0] + ann["bbox"][2], ann["bbox"][1] + ann["bbox"][3]]
        } for ann in anns]

        # --- Pipeline Execution ---
        # 1. Generate a list of base augmented images
        base_augmentations = []
        for i in range(NUM_QUADRANT_ZOOM_IN):
            base_augmentations.append(("quadzoom" + str(i+1), zoom_in_quadrant(original_img.copy(), original_bboxes)))
        for i in range(NUM_CENTRE_ZOOM):
            base_augmentations.append(("centrezoom" + str(i+1), zoom_centre(original_img.copy(), original_bboxes)))
        for i in range(NUM_ROTATE):
            base_augmentations.append(("rotate" + str(i+1), rotate_image(original_img.copy(), original_bboxes)))
        for i in range(NUM_ZOOM_OUT):
            base_augmentations.append(("zoomout" + str(i+1), zoom_out(original_img.copy(), original_bboxes)))
        
        successful_base_augs = [(tag, aug) for tag, aug in base_augmentations if aug[1]]

        final_augmentations = successful_base_augs[:]

        # 2. Randomly apply Bokeh to a set number of images from the pool
        bokeh_pool = [("original", (original_img, original_bboxes))] + successful_base_augs
        
        if bokeh_pool:
            for i in range(NUM_BOKEH):
                chosen_tag, (img_to_bokeh, bboxes_to_bokeh) = random.choice(bokeh_pool)
                bokeh_img, bokeh_bboxes = add_bokeh(img_to_bokeh.copy(), bboxes_to_bokeh)
                final_augmentations.append((f"{chosen_tag}_bokeh{i+1}", (bokeh_img, bokeh_bboxes)))
        
        # 3. Probabilistically apply Gaussian Blur to one image from a similar pool
        if random.random() < GAUSSIAN_BLUR_PROB:
            blur_pool = [("original", (original_img, original_bboxes))] + successful_base_augs
            
            if blur_pool:
                chosen_tag, (img_to_blur, bboxes_to_blur) = random.choice(blur_pool)
                blurred_img, blurred_bboxes = gaussian_blur(img_to_blur.copy(), bboxes_to_blur)
                final_augmentations.append((chosen_tag + "_gauss", (blurred_img, blurred_bboxes)))

        # 4. Randomly apply Sharpen to one image from the pool
        sharp_pool = [("original", (original_img, original_bboxes))] + successful_base_augs
        if sharp_pool:
            chosen_tag, (img_to_sharpen, bboxes_to_sharpen) = random.choice(sharp_pool)
            sharpened_img, sharpened_bboxes = sharpen_image(img_to_sharpen.copy(), bboxes_to_sharpen)
            final_augmentations.append((chosen_tag + "_sharp", (sharpened_img, sharpened_bboxes)))

        # 5. Randomly apply Fade to one image from the pool
        fade_pool = [("original", (original_img, original_bboxes))] + successful_base_augs
        if fade_pool:
            chosen_tag, (img_to_fade, bboxes_to_fade) = random.choice(fade_pool)
            faded_img, faded_bboxes = fade_color(img_to_fade.copy(), bboxes_to_fade)
            final_augmentations.append((chosen_tag + "_faded", (faded_img, faded_bboxes)))

        # 6. Save all generated images and annotations
        base_name = os.path.splitext(img_info['file_name'])[0]
        for tag, (aug_img, aug_bboxes) in final_augmentations:
            new_name = f"{base_name}_{tag}.png"
            out_path = os.path.join(OUTPUT_IMG_DIR, new_name)
            vis_path = os.path.join(OUTPUT_VIS_DIR, new_name)
            
            aug_img.save(out_path)
            visualize(aug_img.copy(), aug_bboxes, vis_path)

            new_images.append({
                "id": next_img_id, "file_name": new_name,
                "width": img_w, "height": img_h
            })
            for obj in aug_bboxes:
                x1, y1, x2, y2 = obj['bbox']
                coco_bbox = [x1, y1, x2 - x1, y2 - y1]
                new_annotations.append({
                    "id": next_ann_id, "image_id": next_img_id,
                    "category_id": name_to_id_map[obj['class']],
                    "bbox": coco_bbox, "area": coco_bbox[2] * coco_bbox[3],
                    "iscrowd": 0
                })
                next_ann_id += 1
            next_img_id += 1

    # Merge original and new data and save the final JSON file
    data["images"].extend(new_images)
    data["annotations"].extend(new_annotations)
    with open(AUG_JSON, "w") as f:
        json.dump(data, f, indent=4)

    print("\n✅ Augmentation complete!")
    print(f"Original images: {len(data['images']) - len(new_images)}")
    print(f"Generated images: {len(new_images)}")
    print(f"Total images for training: {len(data['images'])}")
    print(f"\nImages saved to: {OUTPUT_IMG_DIR}")
    print(f"Visualizations saved to: {OUTPUT_VIS_DIR}")
    print(f"Final JSON saved to: {AUG_JSON}")

if __name__ == "__main__":
    augment_all()

