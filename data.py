import numpy as np


def load_dataset():
    X = np.array([[-4.5], [-4], [-3.5], [-3], [-2.5], [-2],
                  [-1.5], [-1], [-0.5], [20]])
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    return X, y
