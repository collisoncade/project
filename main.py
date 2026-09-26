from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os


def open_images() -> tuple[list[np.array]]:
    imgs_path = 'archive/brain_tumor_dataset/'
    yes_path = imgs_path + 'yes'
    no_path = imgs_path + 'no'
    
    yes_imgs = []
    no_imgs = []
    
    yes_img = Image.open('archive/brain_tumor_dataset/yes/Y1.jpg')
    yes_img_array = np.asarray(yes_img)
    
    yes_imgs.append(yes_img_array)
    
    return (yes_imgs, no_imgs)
    
    # plt.imshow(yes_img, cmap='gray')
    # plt.show()
    
    # for positive_img in os.scandir(yes_path):
    #     ...
        
    # for negative_img in os.scandir(no_path):
    #     ...
    
def extract_symmetry(img: np.array) -> np.array:
    vertical_flipped_img = np.fliplr(img)
    vertical_diff = vertical_flipped_img - img

    horizontal_flipped_img = np.flipud(img)
    horizontal_diff = horizontal_flipped_img - img    
    
    total_diff = vertical_diff + horizontal_diff
    return total_diff

def extract_hotspot(img: np.array, no_imgs: list[np.array]) -> np.array:
    blanket = np.empty(img.shape, dtype=float) + 150
    img_prime = img - blanket
    plt.imshow(img_prime)
    plt.show()
    return img_prime

def extract_features(yes_imgs, no_imgs):
    for img in yes_imgs + no_imgs:
        sym_img = extract_symmetry(img)
        hotspot_img = extract_hotspot(img, no_imgs)
        

if __name__ == "__main__":
    yes_imgs, no_imgs = open_images()
    extract_features(yes_imgs, no_imgs)
    