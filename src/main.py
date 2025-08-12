import cv2
from inputHandling import load_user_image
from difference_generator import generate_differences

def main():
    img = load_user_image()
    if img is None:
        print("Exiting: no image loaded.")
        return

    modified_img, diff_mask = generate_differences(img, num_changes=5)

    cv2.imshow("Original Image", img)
    cv2.imshow("Modified Image", modified_img)
    cv2.imshow("Difference Mask", diff_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save results if you want
    cv2.imwrite("modified_image.jpg", modified_img)
    cv2.imwrite("difference_mask.png", diff_mask)

if __name__ == "__main__":
    main()
