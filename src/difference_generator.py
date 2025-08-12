import cv2
import numpy as np
import random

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

def generate_differences(img, num_changes=4):
    img_modified = img.copy()
    h, w = img.shape[:2]
    diff_mask = np.zeros((h, w), dtype=np.uint8)
    texture = create_dotted_texture()

    for _ in range(num_changes):
        pw = random.randint(40, 100)
        ph = random.randint(40, 100)
        x = random.randint(0, w - pw - 1)
        y = random.randint(0, h - ph - 1)

        change_type = random.choice(['color', 'object', 'texture', 'geo'])

        if change_type == 'color':
            color_tweak_patch(img_modified, x, y, pw, ph)
            diff_mask[y:y+ph, x:x+pw] = 255

        elif change_type == 'object':
            object_modification(img_modified, x, y, pw, ph)
            diff_mask[y:y+ph, x:x+pw] = 255

        elif change_type == 'texture':
            overlay_texture(img_modified, x, y, pw, ph, texture)
            diff_mask[y:y+ph, x:x+pw] = 255

        elif change_type == 'geo':
            img_modified, old_rect, new_rect = geometric_transform(img_modified, x, y, pw, ph)
            ox, oy, ow, oh = old_rect
            nx, ny, nw, nh = new_rect
            diff_mask[oy:oy+oh, ox:ox+ow] = 255
            diff_mask[ny:ny+nh, nx:nx+nw] = 255

    return img_modified, diff_mask
