import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    def __init__(self, max_iter):
        self.max_iter = max_iter
        
    def fit(self, X, y):
        X_shape = X.shape
        X_rows = X_shape[0]
        X_cols = X_shape[1]
        
        w = np.zeros(X_cols).T

        for _ in range(self.max_iter):
            misclassified = []
            for i in range(X_rows):
                if np.sign(np.dot(X[i], w)) != y[i]:
                    misclassified.append([X[i], y[i]])
            point_s = misclassified[np.random.randint(len(misclassified))]
            y_s = point_s[1]
            x_s = point_s[0]
            w = w + (y_s * x_s)
    
        self.W = w
        
        return self
        
    def show_result(self, X, y):
        plt.cla()

        X_train_shape = X.shape
        rows = X_train_shape[0]
        for r in range(rows):
            marker = '+'
            color = 'r'
            if y[r] == -1:
                marker = '*'
                color = 'b'
            plt.scatter(X[r, 1], X[r, 2], marker=marker, color=color)
        plt.xlabel('x')
        plt.ylabel('y')

        axes_ranges = plt.gca()
        x_1 = np.array(axes_ranges.get_xlim())
        y_lim = np.array(axes_ranges.get_ylim())
        x_2 = - (self.W[0]/self.W[2]) - ((self.W[1]/self.W[2]) * x_1)
        plt.ylim(y_lim)
        plt.plot(x_1, x_2, color='black')
        plt.show()
    
    def predict(self, X):
        return np.sign(np.dot(X, self.W.T))
    
    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)