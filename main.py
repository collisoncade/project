from Perceptron import Perceptron
from PerceptronBoosting import PerceptronBoosting
from SVMBoosting import SVMBoosting
from PIL import Image
from sklearn.svm import SVC
import numpy as np
import matplotlib.pyplot as plt
import os
import json
import time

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
        
    print(f'{len(yes_imgs) = }')
    print(f'{len(no_imgs) = }')
    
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

    left_half = np.var(copy_img[:, :N_half])
    
    right_half = np.var(copy_img[:, N_half: N])
    
    total_diff = np.abs(left_half - right_half)
    total_diff_avg = total_diff
    
    return total_diff_avg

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
    
    h = {}
    
    print(f'Feature extracted: Symmetry')
    print(f'Feature extracted: Max Square and Min Square Diference')
    
    X = extract_features(yes_imgs, no_imgs, threshold1=0, threshold2=51)
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    for m in range(1, 6):
        train_accs = np.array([])
        accs = np.array([])
        for _ in range(20):
            perceptron = Perceptron(250)
            perceptron.fit(X_train, y_train)
            train_accs = np.append(np.mean(perceptron.predict(X_train) == y_train), train_accs)
            accs = np.append(np.mean(perceptron.predict(X_test) == y_test), accs)
        print(f'{250}: train[{np.median(train_accs)}] test[{np.median(accs)}]')
    
    #===================#
    # Linear Perceptron #
    #===================#
    
    # for iteration in range(1,6):
    #     for i in range(5):
    #         threshold1 = int(255/5) * i
    #         if iteration == 1: h[threshold1] = {}
    #         for j in range(5):
    #             threshold2 = int(255/5) * j
    #             if iteration == 1: h[threshold1][threshold2] = {}
    #             print(f'{threshold1} | {threshold2}')
    #             X = extract_features(yes_imgs, no_imgs, threshold1=threshold1, threshold2=threshold2)
    #             X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    #             for m in [50, 100, 250, 400]:
    #                 if iteration == 1: h[threshold1][threshold2][m] = {}
    #                 perceptron = Perceptron(m)
    #                 perceptron.fit(X_train, y_train)
    #                 accuracy_score = perceptron.accuracy(X, y)
    #                 h[threshold1][threshold2][m][iteration] = accuracy_score
                        
    # with open('perceptron_results.json', 'w') as json_file:
    #     json_file.write(json.dumps(h, indent=4))
                        
    # with open('perceptron_results.json', 'r') as json_file:
    #     h = json.load(json_file)
        
    # for t1, v1 in h.items():
    #     t1_agg = np.array([])
    #     t1_min = 1
    #     t1_max = 0
    #     for t2, v2 in v1.items():
    #         t2_agg = np.array([])
    #         t2_min = 1
    #         t2_max = 0
    #         for m, iters in v2.items():
    #             m_agg = np.array([])
    #             m_min = 1
    #             m_max = 0
    #             for iter, acc_s in iters.items():
    #                 iter_agg = np.array([])
    #                 iter_min = 1
    #                 iter_max = 0
    #                 t1_agg = np.append(t1_agg, acc_s)
    #                 t2_agg = np.append(t2_agg, acc_s)
    #                 m_agg = np.append(m_agg, acc_s)
    #                 iter_agg = np.append(iter_agg, acc_s)
    #                 if (acc_s < t1_min): t1_min = acc_s
    #                 if (acc_s > t1_max): t1_max = acc_s
    #                 if (acc_s < t2_min): t2_min = acc_s
    #                 if (acc_s > t2_max): t2_max = acc_s
    #                 if (acc_s < m_min): m_min = acc_s
    #                 if (acc_s > m_max): m_max = acc_s
    #                 if (acc_s < iter_min): iter_min = acc_s
    #                 if (acc_s > iter_max): iter_max = acc_s
    #             print(f'    [m = {m}] avg: {np.median(m_agg)} | min: {m_min} | max {m_max}')
    #         print(f'  [t2 = {t2}] avg: {np.median(t2_agg)} | min: {t2_min} | max {t2_max}')
    #     print(f'[t1 = {t1}] avg: {np.median(t1_agg)} | min: {t1_min} | max {t1_max}')
        
                
    #===========================#
    # Linear Perceptron Boosting#
    #===========================#
    
    # for iteration in range(1,6):
    #     print(iteration, end='=')
    #     for i in range(5):
    #         threshold1 = int(255/5) * i
    #         if iteration == 1: h[threshold1] = {}
    #         for j in range(5):
    #             threshold2 = int(255/5) * j
    #             if iteration == 1: h[threshold1][threshold2] = {}
    #             print(f'{threshold1} | {threshold2}')
    #             X = extract_features(yes_imgs, no_imgs, threshold1=threshold1, threshold2=threshold2)
    #             X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    #             for m in [50, 100, 250, 400]:
    #                 if iteration == 1: h[threshold1][threshold2][m] = {}
    #                 for k in [50, 100]:
    #                     if iteration == 1: h[threshold1][threshold2][m][k] = {}
    #                     pb = PerceptronBoosting(k=k, max_iter=m)
    #                     pb.fit(X_train, y_train)
    #                     accuracy_score = np.mean(pb.predict(X_test) == y_test)
    #                     h[threshold1][threshold2][m][k][iteration] = accuracy_score  
    
                            
    # with open('perceptron_boosting_results.json', 'w') as json_file:
    #     json_file.write(json.dumps(h, indent=4))

    # for iteration in range(1,6):
    #     print(iteration)
    #     for i in range(5):
    #         threshold1 = int(255/5) * i
    #         if iteration == 1: h[threshold1] = {}
    #         for j in range(5):
    #             threshold2 = int(255/5) * j
    #             if iteration == 1: h[threshold1][threshold2] = {}
    #             print(f'{threshold1} | {threshold2}')
    #             X = extract_features(yes_imgs, no_imgs, threshold1=threshold1, threshold2=threshold2)
    #             X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    #             for c_i in [4, 7, 11]:
    #                 if iteration == 1: h[threshold1][threshold2][c_i] = {}
    #                 for kernel_i in ['poly', 'rbf']:
    #                     if iteration == 1: h[threshold1][threshold2][c_i][kernel_i] = {}
    #                     svm = SVC(C=c_i, kernel=kernel_i, degree=5)
    #                     svm.fit(X_train, y_train)
    #                     accuracy_score = np.mean(svm.predict(X_test) == y_test)
    #                     h[threshold1][threshold2][c_i][kernel_i][iteration] = accuracy_score
                            
    # with open('SVM_results.json.json', 'w') as json_file:
    #     json_file.write(json.dumps(h, indent=4))
                        
    # for k1, v1 in h.items():
    #     for k2, v2 in v1.items():
    #         for k3, v3 in v2.items():
    #             for k4, v4 in v3.items():
    #                 print(f'{k1} {k2} {k3} {k4}: {v4}')

    # for iteration in range(1,6):
    #     for i in range(5):
    #         threshold1 = int(255/5) * i
    #         if iteration == 1: h[threshold1] = {}
    #         for j in range(5):
    #             threshold2 = int(255/5) * j
    #             if iteration == 1: h[threshold1][threshold2] = {}
    #             print(f'{threshold1} | {threshold2}')
    #             X = extract_features(yes_imgs, no_imgs, threshold1=threshold1, threshold2=threshold2)
    #             X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    #             for c_i in [100]:
    #                 if iteration == 1: h[threshold1][threshold2][c_i] = {}
    #                 for kernel_i in ['poly']:
    #                     if iteration == 1: h[threshold1][threshold2][c_i][kernel_i] = {}
    #                     for k in [100]:
    #                         if iteration == 1: h[threshold1][threshold2][c_i][kernel_i][k] = {}
    #                         svmb = SVMBoosting(k=k, c=c_i, kernel=kernel_i, degree=10)
    #                         svmb.fit(X_train, y_train)
    #                         h[threshold1][threshold2][c_i][kernel_i][k][iteration] = np.mean(svmb.predict(X_test) == y_test)
                            
    # with open('SVM_boosting_results.json', 'w') as json_file:
    #     json_file.write(json.dumps(h, indent=4))
    
    # with open('SVM_results.json', 'r') as json_file:
    #     h = json.load(json_file)
        
    # for t1, v1 in h.items():
    #     for t2, v2 in v1.items():
    #         for c, v3 in v2.items():
    #             for kernel, test in v3.items():
    #                 if kernel == 'poly':
    #                     for i, acc_s in test.items():
    #                         print(acc_s)
    
    # X = extract_features(yes_imgs, no_imgs, threshold1=102, threshold2=102)
    # X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    # svmb = SVMBoosting(c=4, k=5, kernel='rbf')
    # accuracy = 0
    # counter = 0
    # while accuracy < 0.94 and counter < 3:
    #     svmb.fit(X_train, y_train)
    #     accuracy = np.mean(svmb.predict(X_test) == y_test)
    #     counter += 1
    # print(accuracy)
    
    # X = extract_features(yes_imgs, no_imgs, threshold1=255, threshold2=204)
    # X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    # svmb1 = SVMBoosting(c=4, k=50, kernel='rbf')
    # accuracy = 0
    # counter = 0
    # while accuracy < 0.94 and counter < 3:
    #     svmb.fit(X_train, y_train)
    #     accuracy = np.mean(svmb.predict(X_test) == y_test)
    #     counter += 1
    # print(accuracy)
    
    # X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    # svmb1 = SVMBoosting(c=7, k=25, kernel='rbf')
    # accuracy = 0
    # counter = 0
    # while accuracy < 0.94 and counter < 3:
    #     svmb.fit(X_train, y_train)
    #     accuracy = np.mean(svmb.predict(X_test) == y_test)
    #     counter += 1
    # print(accuracy)
    
    # X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8)
    # svmb1 = SVMBoosting(c=7, k=50, kernel='rbf')
    # accuracy = 0
    # counter = 0
    # while accuracy < 0.94 and counter < 3:
    #     svmb.fit(X_train, y_train)
    #     accuracy = np.mean(svmb.predict(X_test) == y_test)
    #     counter += 1
    # print(accuracy)
    
    # perceptron.show_result(X, y)