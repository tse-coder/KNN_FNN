"""K-Nearest Neighbors, from scratch with NumPy. See docs/knn.md."""

from .classifier import KNNClassifier
from .distances import DISTANCES, euclidean, manhattan
from .voting import VOTING, vote, vote_weights
