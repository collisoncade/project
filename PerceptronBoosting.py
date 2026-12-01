from Perceptron import Perceptron
import numpy as np
import time

class PerceptronBoosting:
    def __init__(self, max_iter=5, k=10):
        self.k = k
        self.max_iter = max_iter
        self.classifiers = np.array([])
        self.classifier_contributions = np.array([])
    
    def fit(self, X, y):
        n = len(X)
        w = np.ones(n) / n
        
        i = 0
        while i < self.k:
            random_idxs = np.random.choice(n, size=n, p=w)
            h_i = Perceptron(self.max_iter)
            h_i.fit(X[random_idxs], y[random_idxs])
            
            e_t = 0
            preds = np.array([h_i.predict(X[p]) for p in range(n)])
            misses = preds != y
            e_t = np.sum(w[misses])
                    
            if e_t >= 0.5: continue
            if e_t == 0:
                self.classifiers.append(h_i)
                self.classifier_contributions.append(1)
                break
                    
            B_t = np.log((1 - e_t) / e_t)
                
            w[misses] *= np.exp(B_t)
            w /= np.sum(w)
            
            self.classifiers = np.append(self.classifiers, h_i)
            self.classifier_contributions = np.append(self.classifier_contributions, B_t)
            i += 1
            
    def predict(self, X):
        S = np.zeros(len(X))
        for B, h_i in zip(self.classifier_contributions, self.classifiers):
            S += B * np.array([h_i.predict(x) for x in X])
        predictions = np.sign(S)
        predictions[predictions == 0] = 1
        return predictions