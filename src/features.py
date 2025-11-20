import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

class HOGExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, pixels_per_cell=(16, 16), cells_per_block=(2, 2), orientations=9):
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.orientations = orientations

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        hog_features = []
        for img in X:
            hog_desc = hog(
                img,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm="L2-Hys"
            )
            hog_features.append(hog_desc)
        
        return np.array(hog_features)

def create_feature_pipeline():
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([
        ("hog", HOGExtractor()),
        ("scaler", StandardScaler())
    ])

    return pipeline
