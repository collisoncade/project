from sklearn.svm import SVC
import numpy as np

class SVMBoosting:
    def __init__(self, k=10, c=5, kernel='linear', degree=3):
        self.k = k
        self.c = c
        self.kernel = kernel
        self.classifiers = np.array([])
        self.classifier_contributions = np.array([])
        self.degree = degree
    
    def fit(self, X, y):
        X_shape = X.shape
        n = X_shape[0]
        X_cols = X_shape[1]
        X_random = np.array([])
        y_random = np.array([])
        for i in range(n):
            rand_idx = np.random.randint(0, n)
            X_random = np.append(X_random, X[rand_idx])
            y_random = np.append(y_random, y[rand_idx])
        X_random = X_random.reshape((n, X_cols))
        y_random = y_random.T
        
        w = np.zeros(n) + (1/n)
        
        i = 0
        while i < self.k:
            h_i = SVC(C=self.c, kernel=self.kernel, degree=self.degree)
            h_i.fit(X_random, y_random)
            e_t = 0
            for j in range(n):
                random_sample = X_random[j].reshape(1, -1)
                if y_random[j] != h_i.predict(random_sample):
                    e_t += w[j]
            B_t = np.log((1 - e_t) / e_t)
            w = w * (np.e ** B_t)
            self.classifiers = np.append(self.classifiers, h_i)
            self.classifier_contributions = np.append(self.classifier_contributions, B_t)
            i += 1
            
    def predict(self, X):
        predictions = np.array([])
        for i in range(len(X)):
            S = 0
            for j in range(self.k):
                X_i = X[i].reshape(1, -1)
                S += self.classifier_contributions[j] * self.classifiers[j].predict(X_i)
            predictions = np.append(predictions, np.sign(S))
        return predictions