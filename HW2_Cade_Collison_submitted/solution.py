import numpy as np
import sys
from helper import *

def show_images(data):
    """Show the input images and save them.

    Args:
        data: A stack of two images from train data with shape (2, 16, 16).
              Each of the image has the shape (16, 16)

    Returns:
        Do not return any arguments. Save the plots to 'image_1.*' and 'image_2.*' and
        include them in your report
    """
    ### YOUR CODE HERE

    image1 = data[0]
    plt.imshow(image1, cmap='gray')
    plt.savefig('image_1.jpg')
    plt.cla()
    
    image2 = data[1]
    plt.imshow(image2, cmap='gray')
    plt.savefig('image_2.jpg')
    plt.cla()

    ### END YOUR CODE


def show_features(X, y, save=True):
    """Plot a 2-D scatter plot in the feature space and save it. 

    Args:
        X: An array of shape [n_samples, n_features].
        y: An array of shape [n_samples,]. Only contains 1 or -1.
        save: Boolean. The function will save the figure only if save is True.

    Returns:
        Do not return any arguments. Save the plot to 'train_features.*' and include it
        in your report.
    """
    ### YOUR CODE HERE

    X_train_shape = X.shape
    rows = X_train_shape[0]
    for r in range(rows):
        marker = '*'
        color = 'r'
        if y[r] == -1:
            marker = '+'
            color = 'b'
        plt.scatter(X[r,0], X[r,1], marker=marker, color=color)
    plt.xlabel('symmetry')
    plt.ylabel('intensity')
    if save:
        plt.savefig('train_features.png')

    ### END YOUR CODE


class Perceptron(object):
    
    def __init__(self, max_iter):
        self.max_iter = max_iter

    def fit(self, X, y):
        """Train perceptron model on data (X,y).

        Args:
            X: An array of shape [n_samples, n_features].
            y: An array of shape [n_samples,]. Only contains 1 or -1.

        Returns:
            self: Returns an instance of self.
        """
        ### YOUR CODE HERE
        
        X_shape = X.shape
        row_length = X_shape[0]
        features_length = X_shape[1]

        w = np.zeros(features_length)

        for i in range(self.max_iter):
            misclassified = []
            for j in range(row_length):
                if np.sign(np.dot(X[j], w)) != y[j]:
                    misclassified.append([X[j], y[j]])
            point_s = misclassified[np.random.randint(len(misclassified))]
            y_s = point_s[1]
            x_s = point_s[0]
            w = w + (y_s * x_s)
            
        self.W = w

        # After implementation, assign your weights w to self as below:
        # self.W = w
        
        ### END YOUR CODE
        
        return self

    def get_params(self):
        """Get parameters for this perceptron model.

        Returns:
            W: An array of shape [n_features,].
        """
        if self.W is None:
            print("Run fit first!")
            sys.exit(-1)
        return self.W

    def predict(self, X):
        """Predict class labels for samples in X.

        Args:
            X: An array of shape [n_samples, n_features].

        Returns:
            preds: An array of shape [n_samples,]. Only contains 1 or -1.
        """
        ### YOUR CODE HERE

        return np.sign(np.dot(X, self.W))

        ### END YOUR CODE

    def score(self, X, y):
        """Returns the mean accuracy on the given test data and labels.

        Args:
            X: An array of shape [n_samples, n_features].
            y: An array of shape [n_samples,]. Only contains 1 or -1.

        Returns:
            score: An float. Mean accuracy of self.predict(X) wrt. y.
        """
        ### YOUR CODE HERE

        return np.mean(self.predict(X) == y)

        ### END YOUR CODE




def show_result(X, y, W):
    """Plot the linear model after training. 
       You can call show_features with 'save' being False for convenience.

    Args:
        X: An array of shape [n_samples, 2].
        y: An array of shape [n_samples,]. Only contains 1 or -1.
        W: An array of shape [n_features,].
    
    Returns:
        Do not return any arguments. Save the plot to 'result.*' and include it
        in your report.
    """
    ### YOUR CODE HERE

    X_shape = X.shape
    rows_length = X_shape[0]

    plt.cla()
    show_features(X, y, save=False)
    axes_ranges = plt.gca()
    x_1 = np.array(axes_ranges.get_xlim())
    y_lim = np.array(axes_ranges.get_ylim())
    x_2 = - (W[0]/W[2]) - ((W[1]/W[2]) * x_1)
    plt.ylim(y_lim)
    plt.plot(x_1, x_2, color='black')
    plt.savefig('result.png')

    ### END YOUR CODE



def test_perceptron(max_iter, X_train, y_train, X_test, y_test):

    # train perceptron
    model = Perceptron(max_iter)
    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    W = model.get_params()

    # test perceptron model
    test_acc = model.score(X_test, y_test)

    return W, train_acc, test_acc