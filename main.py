from Perceptron import Perceptron
from PerceptronBoosting import PerceptronBoosting
from SVMBoosting import SVMBoosting
from PIL import Image
from sklearn.svm import SVC
import numpy as np
import matplotlib.pyplot as plt
import os

def train_test_split(X, y, train_size=0.7):
    X_copy = np.copy(X)
    y_copy = np.copy(y)
    
    X_shape = X.shape
    
    idxs = [i for i in range(len(X_copy))]
    np.random.shuffle(idxs)
    split_idx = int(len(X) * train_size)
    
    X_train = np.array([])
    y_train = np.array([])
    for i in range(split_idx):
        X_train = np.append(X_train, X_copy[idxs[i], :])
        y_train = np.append(y_train, y_copy[idxs[i]])
    X_train = X_train.reshape((split_idx, X_shape[1]))
        
    X_test = np.array([])
    y_test = np.array([])
    for i in range(split_idx, len(X)):
        X_test = np.append(X_test, X_copy[idxs[i], :])
        y_test = np.append(y_test, y_copy[idxs[i]])
    X_test = X_test.reshape((len(X_copy) - split_idx, X_shape[1]))
    
    return X_train, X_test, y_train, y_test
    

def THRESHOLD_TO_ZERO(img, threshold=30):
    img = np.where(img < threshold, 0, img)
                
def BOOST_DISCOURAGE_THRESHOLD(img, threshold=125, boost_add=0, boost_set=0, discourage_sub=0, discourage_set=0):
    if discourage_sub:
        img = np.where(img < threshold, img - discourage_sub, img)
    else:
        img = np.where(img < threshold, discourage_set, img)
        
    if boost_add:
        img = np.where(img >= threshold, img + discourage_sub, img)
    else:
        img = np.where(img >= threshold, boost_set, img)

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

def extract_symmetry(img: np.array, threshold=125) -> np.array:
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    M_half = int(M/2)
    N_half = int(N/2)
    copy_img = img.copy()
    BOOST_DISCOURAGE_THRESHOLD(img, threshold=threshold, boost_set=255)
    
    if M_half != M - M_half: M -= 1
    if N_half != N - N_half: N -= 1

    left_half = copy_img[:, :N_half]
    left_half_sum = np.median(left_half) * np.average(left_half)
    
    right_half = copy_img[:, N_half: N]
    right_half_sum = np.median(right_half) * np.average(right_half)
    
    total_diff = np.abs(left_half_sum - right_half_sum)
    total_diff_avg = total_diff
    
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

def extract_max_min_square_diff(img: np.array, threshold=125):
    img_shape = img.shape
    M = img_shape[0]
    N = img_shape[1]
    top_of_brain = 0
    bottom_of_brain = M - 1
    left_of_brain = 0
    right_of_brain = N - 1
    BOOST_DISCOURAGE_THRESHOLD(img, threshold=threshold, boost_set=255)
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
    square_size = third_of_row * half_col
    max_square = 0
    square_1 = np.sum(img[top_of_brain:third_of_row, left_of_brain:half_col]) / square_size
    square_2 = np.sum(img[top_of_brain:third_of_row, 2 * half_col:right_of_brain]) / square_size
    square_3 = np.sum(img[third_of_row:2 * third_of_row, left_of_brain:half_col]) / square_size
    square_4 = np.sum(img[third_of_row:2 * third_of_row, 2 * half_col:right_of_brain]) / square_size
    square_5 = np.sum(img[2 * third_of_row:bottom_of_brain, left_of_brain:half_col]) / square_size
    square_6 = np.sum(img[2 * third_of_row:bottom_of_brain, 2 * half_col:right_of_brain]) / square_size
    
    max_square = np.max([square_1, square_2, square_3, square_4, square_5, square_6])
    min_square = np.min([square_1, square_2, square_3, square_4, square_5, square_6])
    return max_square - min_square

def extract_features(yes_imgs, no_imgs, plot=False, threshold1=125, threshold2=125):
    x_1 = []
    x_2 = []
    augmented = []
    
    print(f'Feature extracted: Symmetry')
    print(f'Feature extracted: Max Square and Min Square Diference')
    
    for img in yes_imgs:
        img_contents = img[:-2].copy()
        img_contents = img_contents.reshape((img[-2], img[-1]))
        x_1.append(extract_symmetry(img_contents, threshold=threshold1))
        x_2.append(extract_max_min_square_diff(img_contents, threshold=threshold2))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='+', color='red')
        
    for img in no_imgs:
        img_contents = img[:-2].copy()
        img_contents = img_contents.reshape((img[-2], img[-1]))
        x_1.append(extract_symmetry(img_contents, threshold=threshold1))
        x_2.append(extract_max_min_square_diff(img_contents, threshold=threshold2))
        if plot: plt.plot(x_1[-1], x_2[-1], marker='*', color='blue')
        
    for _ in x_1: augmented.append(1)
    
    if plot: plt.show()
    
    X = np.array(augmented + x_1 + x_2).reshape((len(x_1), 3))
        
    return X
        

if __name__ == "__main__":
    yes_imgs, no_imgs, y = open_images()
    y = np.array(y)
    
    for i in range(1,6):
        for j in range(1, 6):
            print(f'{(255/5) * i} | {(255/5) * j}')
            X = extract_features(yes_imgs, no_imgs, threshold1=(255/5)*i, threshold2=(255/5)*j)
            X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
            
            # for m in [5, 50, 100, 250, 400]:
            #     print(f'PLA iteractions: {m}')
            #     perceptron = Perceptron(m)
            #     perceptron.fit(X_train, y_train)
            #     print(f'\tPerceptron accuracy: {perceptron.accuracy(X, y)}')                  
                
            #     pb = PerceptronBoosting(k=10, max_iter=m)
            #     pb.fit(X_train, y_train)
            #     print(f'\tPerceptron Boosting: {np.mean(pb.predict(X_test) == y_test)}')
                
            for c_i in [4, 7, 11]:
                print(f'c = {c_i}', end='')
                # for kernel_i in ['poly', 'rbf', 'sigmoid']:
                for kernel_i in ['rbf']:
                    print(f' kernel = {kernel_i}', end='')
                    svm = SVC(C=c_i, kernel=kernel_i)
                    svm.fit(X_train, y_train)
                    preds = svm.predict(X_test)
                    accurate_classifications = 0
                    for l in range(len(preds)):
                        accurate_classifications += (y_test[l] == preds[l])
                    
                    # print(f' Classification accuracy: {(accurate_classifications / len(y_test)) * 100 :2f} [{len(svm.support_vectors_)}]%')
                    # print(f'\t\tSupport Vectors Count: {len(svm.support_vectors_)}\n')
                    
                    svmb = SVMBoosting(k=10, c=c_i, kernel=kernel_i)
                    svmb.fit(X_train, y_train)
                    print(f'SVM Boosting: {np.mean(svmb.predict(X_test) == y_test)}')
    
    # perceptron.show_result(X, y)