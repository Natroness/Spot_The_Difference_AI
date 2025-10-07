import cv2
import numpy as np
import random
from sklearn.cluster import KMeans


def color_tweak_patch(img, x, y, w, h):
    patch = img[y:y+h, x:x+w]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[...,0] = (hsv[...,0] + random.randint(-15, 15)) % 180
    hsv[...,1] = np.clip(hsv[...,1] + random.randint(-40, 40), 0, 255)
    hsv[...,2] = np.clip(hsv[...,2] + random.randint(-30, 30), 0, 255)
    hsv = hsv.astype(np.uint8)
    patch_mod = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    img[y:y+h, x:x+w] = patch_mod

def object_modification(img, x, y, w, h):
    patch = img[y:y+h, x:x+w]
    mean_color = cv2.mean(patch)[:3]
    img[y:y+h, x:x+w] = np.array(mean_color, dtype=np.uint8)

def create_dotted_texture(size=50, dot_radius=3, dot_spacing=10):
    texture = np.ones((size, size, 3), dtype=np.uint8) * 255
    for i in range(dot_spacing//2, size, dot_spacing):
        for j in range(dot_spacing//2, size, dot_spacing):
            cv2.circle(texture, (i, j), dot_radius, (0, 0, 0), -1)
    return texture

def overlay_texture(img, x, y, w, h, texture_img, alpha=0.4):
    patch = img[y:y+h, x:x+w]
    texture_resized = cv2.resize(texture_img, (w, h))
    blended = cv2.addWeighted(patch, 1 - alpha, texture_resized, alpha, 0)
    img[y:y+h, x:x+w] = blended

def geometric_transform(img, x, y, w, h):
    patch = img[y:y+h, x:x+w]
    center = (w//2, h//2)

    angle = random.uniform(-20, 20)
    scale = random.uniform(0.8, 1.2)

    M = cv2.getRotationMatrix2D(center, angle, scale)
    rotated = cv2.warpAffine(patch, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    dx = random.randint(-15, 15)
    dy = random.randint(-15, 15)

    img_modified = img.copy()
    img_modified[y:y+h, x:x+w] = rotated

    new_x = min(max(x + dx, 0), img.shape[1] - w)
    new_y = min(max(y + dy, 0), img.shape[0] - h)

    mean_color = cv2.mean(patch)[:3]
    img_modified[y:y+h, x:x+w] = np.array(mean_color, dtype=np.uint8)
    img_modified[new_y:new_y+h, new_x:new_x+w] = rotated

    return img_modified, (x, y, w, h), (new_x, new_y, w, h)

def generate_differences(img, n_clusters=5, shift_hue=15, shift_sat=40):
    """
    Generates differences by applying color shifts on random color clusters.
    """
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    img_reshaped = img_hsv.reshape((-1, 3))

    # KMeans clustering on HSV pixels
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(img_reshaped)

    labels_img = labels.reshape((h, w))

    img_mod = img_hsv.copy()
    diff_mask = np.zeros((h, w), dtype=np.uint8)

    # Pick random cluster(s) to modify
    clusters_to_modify = random.sample(range(n_clusters), 2)  # modify 2 clusters

    for cluster_id in clusters_to_modify:
        mask = (labels_img == cluster_id)
        # Hue shift with wrap-around 0-179
        img_mod[..., 0][mask] = (img_mod[..., 0][mask].astype(int) + random.randint(-shift_hue, shift_hue)) % 180
        # Saturation shift and clamp 0-255
        img_mod[..., 1][mask] = np.clip(img_mod[..., 1][mask].astype(int) + random.randint(-shift_sat, shift_sat), 0, 255)

        diff_mask[mask] = 255

    img_mod_bgr = cv2.cvtColor(img_mod, cv2.COLOR_HSV2BGR)

    return img_mod_bgr, diff_mask
