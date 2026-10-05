import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    def __init__(self, max_iter):
        self.max_iter = max_iter
        
    def fit(self, X, y):
        rows = len(X)
        
        w = np.zeros(len(X))

        for _ in range(self.max_iter):
            misclassified = []
            for j in range(rows):
                print(X[j], y[j])
                if np.sign(np.dot(X[j], w)) != y[j]:
                    misclassified.append([X[j], y[j]])
            point_s = misclassified[np.random.randint(len(misclassified))]
            y_s = point_s[1]
            x_s = point_s[0]
            w = w + (y_s * x_s)
    
        self.W = w
        
    def show_result(self, X, y):
        plt.cla()

        X_train_shape = X.shape
        rows = X_train_shape[0]
        for r in range(rows):
            marker = '*'
            color = 'r'
            if y[r] == -1:
                marker = '+'
                color = 'b'
            plt.scatter(X[r,0], X[r,1], marker=marker, color=color)
        plt.xlabel('x')
        plt.ylabel('y')

        axes_ranges = plt.gca()
        x_1 = np.array(axes_ranges.get_xlim())
        y_lim = np.array(axes_ranges.get_ylim())
        x_2 = - (self.W[0]/self.W[2]) - ((self.W[1]/self.W[2]) * x_1)
        plt.ylim(y_lim)
        plt.plot(x_1, x_2, color='black')
        plt.savefig('result.png')
    
    def predict(self, X):
        return np.sign(np.dot(self.W.T, X))