#In this script we will work on the input handling for the user
#here we will ask user to input the image and let program read the imamge
#Also, if the image seems to be missing, we will display some error message


import cv2
import os


#creating function to let user input the file
def load_user_image():
    #asking user to input the image directory
    image_path = input("Enter the path to your image: ").strip()
    print(f"User entered path: {image_path}")

    #to know if it didn't find the image in the path
    if not os.path.isfile(image_path):
        print("❌ File not found. Please try again.")
        return None
    #To make sure its valid image
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not read the image. Make sure it's a valid image file.")
        return None
    #to know image is ready
    print(f"✅ Image loaded: {image_path} | Shape: {img.shape}")
    return img

image = load_user_image()
print("load_user_image() finished")


# if there is image
if image is not None:
    print("Displaying the image now...")
    #using cv2 to display the image in a window
    cv2.imshow("User Image", image)
    #closing the window if any key pressed
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No image to display, exiting.")
