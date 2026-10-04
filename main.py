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
    
    for img in os.scandir(yes_path):
        yes_img = Image.open(img)
        yes_imgs.append(np.asarray(yes_img).astype(np.uint32))
        
    for img in os.scandir(no_path):
        no_img = Image.open(img)
        no_imgs.append(np.asarray(no_img).astype(np.uint32))
    
    return (yes_imgs, no_imgs)

def extract_symmetry(img: np.array) -> np.array:
    vertical_flipped_img = np.fliplr(img)
    vertical_diff = vertical_flipped_img - img

    # horizontal_flipped_img = np.flipud(img)
    # horizontal_diff = horizontal_flipped_img - img   
    
    # total_diff = np.average(vertical_diff - horizontal_diff)
    total_diff = np.average(vertical_diff)
    return total_diff

def extract_hotspot(img: np.array) -> np.average:
    img_shape = img.shape
    if len(img_shape) != 3:
        return 1000
    img_magnitude = np.empty(img_shape[:-1])
    for x in range(img_shape[0]):
        for y in range(img_shape[1]):
            img_pixel = img[x][y]
            magnitude = (img_pixel[...,0] * 15)
            if magnitude < 1_800: magnitude = 0
            img_magnitude[x][y] = magnitude
    img_magnitude_avg = np.average(img_magnitude)
    return img_magnitude_avg

def extract_features(yes_imgs, no_imgs):
    for img in yes_imgs:
        x = extract_symmetry(img)
        y = extract_hotspot(img)
        plt.plot(x, y, marker='+', color='red')
        
    for img in no_imgs:
        x = extract_symmetry(img)
        y = extract_hotspot(img)
        plt.plot(x, y, marker='o', color='blue')
        
    plt.show()
        

if __name__ == "__main__":
    yes_imgs, no_imgs = open_images()
    extract_features(yes_imgs[:10], no_imgs[:10])
    