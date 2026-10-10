from Perceptron import Perceptron
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

def sigmoid(x):
    return 1 / (1 + (np.e ** (-x)))

def THRESHOLD_TO_ZERO(img, M, N, threshold=30):
    for y in range(M):
        for x in range(N):
            if img[y, x] < threshold:
                img[y, x] = 0

def open_images() -> tuple[list[np.array]]:
    imgs_path = 'archive/brain_tumor_dataset/'
    yes_path = imgs_path + 'yes_shaped'
    no_path = imgs_path + 'no_shaped'
    
    yes_imgs = []
    no_imgs = []
    labels = []
    
    for img in os.scandir(yes_path):
        yes_img = Image.open(img)
        yes_img_array = np.array(yes_img)
        yes_img_array_shape = yes_img_array.shape
        yes_img_array = np.append(yes_img_array, yes_img_array_shape[0])
        yes_img_array = np.append(yes_img_array, yes_img_array_shape[1])
        yes_imgs.append(yes_img_array)
        labels.append(1)
        
    for img in os.scandir(no_path):
        no_img = Image.open(img)
        no_img_array = np.asarray(no_img)
        no_img_array_shape = no_img_array.shape
        no_img_array = np.append(no_img_array, no_img_array_shape[0])
        no_img_array = np.append(no_img_array, no_img_array_shape[1])
        no_imgs.append(no_img_array)
        labels.append(-1)
    
    return yes_imgs, no_imgs, labels

def extract_symmetry(img: np.array) -> np.array:
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    M_half = int(M/2)
    N_half = int(N/2)
    copy_img = img.copy()
    
    if M_half != M - M_half: M -= 1
    if N_half != N - N_half: N -= 1

    left_half = copy_img[:, :N_half]
    left_half_sum = np.sum(left_half)
    
    right_half = copy_img[:, N_half: N]
    right_half_sum = np.sum(right_half)
    
    total_diff = np.abs(left_half_sum - right_half_sum)
    total_diff_avg = np.average(total_diff)
    
    return total_diff_avg

def extract_center_emphasis(img: np.array):
    img_shape = img.shape
    rows = img_shape[0]
    cols = img_shape[1]
    qtr_rows = int(rows/4)
    qtr_cols = int(cols/4)
    
    copy_img = img.copy()
    copy_img = img[qtr_rows: 3 * qtr_rows, qtr_cols: 3 * qtr_cols]
    
    return np.average(copy_img)

def extract_max_square(img: np.array):
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    top_of_brain = 0
    bottom_of_brain = M - 1
    left_of_brain = 0
    right_of_brain = N - 1
    while np.sum(img[top_of_brain, :]) == 0:
        top_of_brain += 1
    while np.sum(img[bottom_of_brain, :]) == 0:
        bottom_of_brain -= 1
    while np.sum(img[:, left_of_brain]) == 0:
        left_of_brain += 1
    while np.sum(img[:, right_of_brain]) == 0:
        right_of_brain -= 1
    
    third_of_row = int(bottom_of_brain-top_of_brain/3)
    half_col = int(right_of_brain-left_of_brain/2)
    max_square = 0
    square_1 = np.sum(img[top_of_brain:third_of_row, left_of_brain:half_col])
    square_2 = np.sum(img[top_of_brain:third_of_row, 2 * half_col:right_of_brain])
    square_3 = np.sum(img[third_of_row:2 * third_of_row, left_of_brain:half_col])
    square_4 = np.sum(img[third_of_row:2 * third_of_row, 2 * half_col:right_of_brain])
    square_5 = np.sum(img[2 * third_of_row:bottom_of_brain, left_of_brain:half_col])
    square_6 = np.sum(img[2 * third_of_row:bottom_of_brain, 2 * half_col:right_of_brain])
    
    max_square = np.max([square_1, square_2, square_3, square_4, square_5, square_6])
    return max_square

def extract_features(yes_imgs, no_imgs, plot=False):
    x_1 = []
    x_2 = []
    augmented = []
    
    print(f'Feature extracted: Symmetry')
    print(f'Feature extracted: Center Emphasis')
    
    for img in yes_imgs:
        img_contents = img[:-2].copy()
        img_contents = img_contents.reshape((img[-2], img[-1]))
        x_1.append(extract_symmetry(img_contents))
        x_2.append(extract_max_square(img_contents))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='+', color='red')
        
    for img in no_imgs:
        img_contents = img[:-2].copy()
        img_contents = img_contents.reshape((img[-2], img[-1]))
        x_1.append(extract_symmetry(img_contents))
        x_2.append(extract_max_square(img_contents))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='*', color='blue')
        
    for _ in x_1: augmented.append(1)
    
    if plot: plt.show()
    
    X = np.array(augmented + x_1 + x_2).reshape((len(x_1), 3))
        
    return X
        

if __name__ == "__main__":
    yes_imgs, no_imgs, y = open_images()
    
    X = extract_features(yes_imgs, no_imgs, plot=True)
            
    for m in [20, 50, 100, 250, 500]:
        print(f'PLA iteractions: {m}')
        perceptron = Perceptron(m)
        perceptron.fit(X, y)
        print(f'\taccuracy: {perceptron.accuracy(X, y)}')
    # perceptron.show_result(X, y)