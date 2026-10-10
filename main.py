from Perceptron import Perceptron
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

def sigmoid(x):
    return 1 / (1 + (np.e ** (-x)))

def open_images() -> tuple[list[np.array]]:
    imgs_path = 'archive/brain_tumor_dataset/'
    yes_path = imgs_path + 'yes_shaped'
    no_path = imgs_path + 'no_shaped'
    
    yes_imgs = []
    no_imgs = []
    labels = []
    
    for img in os.scandir(yes_path):
        yes_img = Image.open(img)
        yes_img_array = np.asarray(yes_img).astype(np.uint32)
        yes_imgs.append(yes_img_array)
        labels.append(1)
        
    for img in os.scandir(no_path):
        no_img = Image.open(img)
        no_img_array = np.asarray(no_img).astype(np.uint32)
        no_imgs.append(no_img_array)
        labels.append(-1)
    
    return yes_imgs, no_imgs, labels

def extract_symmetry(img: np.array) -> np.array:
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    M_half = int(M/2)
    N_half = int(N/2)
    
    if M_half != M - M_half:
        M -= 1
        
    if N_half != N - N_half:
        N -= 1

    left_half = img[:, :N_half]
    left_half_mean = np.mean(left_half)
    
    right_half = img[:, N_half: N]
    right_half_mean = np.mean(right_half)
    
    total_diff = np.abs(left_half_mean - right_half_mean)
    total_diff_avg = np.average(total_diff)
    
    return total_diff_avg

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

def extract_similarity(img):
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    M_half = int(M/2)
    N_half = int(N/2)
    
    if M_half != M - M_half:
        M -= 1
        
    if N_half != N - N_half:
        N -= 1

    left_half = img[:, :N_half]
    left_half_norm = left_half / np.linalg.norm(left_half)
    
    right_half = img[:, N_half: N]
    right_half_norm = right_half / np.linalg.norm(right_half)
    
    total_diff = np.abs(left_half_norm - right_half_norm)
    total_diff_avg = np.average(total_diff)
    
    return total_diff_avg

def extract_features(yes_imgs, no_imgs, plot=False):
    x_1 = []
    x_2 = []
    
    for img in yes_imgs:
        x_1.append(extract_symmetry(img))
        x_2.append(extract_similarity(img))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='+', color='red')
        
    for img in no_imgs:
        x_1.append(extract_symmetry(img))
        x_2.append(extract_similarity(img))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='*', color='blue')
        
    if plot: plt.show()
        
    X = np.array(x_1 + x_2).reshape((len(x_1), 2))
        
    return X
        

if __name__ == "__main__":
    yes_imgs, no_imgs, y = open_images()
    X = extract_features(yes_imgs, no_imgs, plot=True)
    
    # perceptron = Perceptron(500)
    # perceptron.fit(X, y)
    # perceptron.show_result(X, y)