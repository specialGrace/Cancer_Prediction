# Skin Cancer Prediction with Keras

This project classifies skin lesions into 7 different types using a Convolutional Neural Network (CNN) built with Keras / TensorFlow.

## Dataset

I use the **HAM10000** dataset (Human Against Machine with 10000 training images).

- `hmnist_28_28_RGB.csv` → 28×28 color images 
- `HAM10000_images_part1` → extra information about each image
- `HAM10000_images_part2` → extra information about each image

### Classes

| Label | Code  | Full Name                          | Type          |
|-------|-------|------------------------------------|---------------|
| 0     | akiec | Actinic keratoses / Bowen's disease| Premalignant  |
| 1     | bcc   | Basal cell carcinoma               | Malignant     |
| 2     | bkl   | Benign keratosis-like lesions      | Benign        |
| 3     | df    | Dermatofibroma                     | Benign        |
| 4     | nv    | Melanocytic nevi (common moles)    | Benign        |
| 5     | vasc  | Vascular lesions                   | Benign        |
| 6     | mel   | Melanoma                           | Malignant     |

## Project Structure

```
cancer_prediction/
│
├── data/
│   ├── HAM10000_images_part_2/
│   └── hmnist_28_28_RGB.csv
│
├── venv/
├── Cancer_Prediction.ipynb
└── requirements.txt
```

## How to Run (Step by Step)

### 1. Create virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

### 2. Install packages

```bash
pip install -r requirements.txt
```

### 3. Put the data file in the right place

Copy `hmnist_28_28_RGB.csv` into the same folder as the notebook  
**or** put it inside a `data/` folder and change the path in the notebook.

### 4. Open the notebook

Open `Skin_Cancer_Simple_CSV.ipynb` in VS Code and run all cells from top to bottom.

## What the Notebook Does

1. Loads the CSV file
2. Shows class distribution
3. Converts the flat numbers back into 28×28×3 images
4. Splits data into Train / Validation / Test
5. Builds a simple CNN
6. Trains the model (with class weights because the data is imbalanced)
7. Shows accuracy, classification report and confusion matrix
8. Saves the trained model
9. Shows an example prediction

## Requirements

See `requirements.txt`. Main packages:

- tensorflow
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Tips

- The dataset is imbalanced (lots of "nv" = moles). That is why we use `class_weight`.
- 28×28 images are small, so accuracy will not be as high as models trained on full-size photos, but it is perfect for learning.
- You can later try the full-resolution images version if you want better performance.

---

**Created for learning purposes.**  
Feel free to experiment with the model architecture, learning rate, or data augmentation!