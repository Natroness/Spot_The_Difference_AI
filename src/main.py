import cv2
from inputHandling import load_user_image
from difference_generator import generate_differences

def show_images(images):
    for title, img in images:
        cv2.imshow(title, img)
    print("Press any key in any image window to close all windows.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    img = load_user_image()
    if img is None:
        print("Exiting: no image loaded.")
        return

    modified_img, diff_mask = generate_differences(img)

    show_images([
        ("Original Image", img),
        ("Modified Image", modified_img),
        ("Difference Mask", diff_mask)
    ])

    # Save results if you want
    cv2.imwrite("modified_image.jpg", modified_img)
    cv2.imwrite("difference_mask.png", diff_mask)

if __name__ == "__main__":
    main()
