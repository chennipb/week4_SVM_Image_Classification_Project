import os
import numpy as np
from sklearn.model_selection import train_test_split
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize

def load_images_from_folder(folder, label, img_size=(128, 128)):
    images = []
    labels = []

    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        try:
            img = imread(img_path)
            if img.ndim == 3:
                img = rgb2gray(img)
            img = resize(img, img_size, anti_aliasing=True)
            images.append(img)
            labels.append(label)
        except:
            continue
        
    return images, labels

def load_dataset(raw_dir="data/raw", img_size=(128, 128)):
    normal_dir = os.path.join(raw_dir, "NORMAL")
    pneumonia_dir = os.path.join(raw_dir, "PNEUMONIA")

    X_normal, y_normal = load_images_from_folder(normal_dir, 0, img_size)
    X_pneu, y_pneu = load_images_from_folder(pneumonia_dir, 1, img_size)

    X = np.array(X_normal + X_pneu)
    y = np.array(y_normal + y_pneu)

    return X, y

def create_train_test_split(raw_dir="data/raw", test_size=0.2, img_size=(128, 128)):
    X, y = load_dataset(raw_dir, img_size)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42
    )

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = create_train_test_split()
    print("Train:", X_train.shape, " Test:", X_test.shape)
