import numpy as np
from collections import Counter

class KNN:
  
  def __init__(self, k=3):
    self.k = k

  def fit(self,X, y):
    self.X_train = X
    self.y_train = y

  def  euclidean_distance(self, x1, x2):
    return np.sqrt(np.sum((x1-x2)**2))


  def predict(self, X):
    predicted_labels = [self._predict(x) for x in X]
    return np.array(predicted_labels)

  def _predict(self, x):
    # compute distances
    distances = []
    for i in range(len(self.X_train)):
      x_train = self.X_train[i]
      d=self.euclidean_distance(x,x_train)
      distances.append(d)

    #get k nearest samples, labels
    k_indicies = np.argsort(distances)[:self.k]
    k_labels = [self.y_train[i] for i in k_indicies]

    #majority vote, most common class
    most_common = Counter(k_labels).most_common(1)
    return most_common[0][0]