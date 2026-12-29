# AI-Based Semiconductor Wafer Defect Classification Using CNN

## Project Overview
This project uses Machine Learning and Deep Learning techniques to classify semiconductor wafer defects using wafer map images from the WM-811K dataset.

A Convolutional Neural Network (CNN) is developed to identify different wafer defect patterns and support semiconductor manufacturing quality analysis.

## Objectives
- Understand semiconductor wafer defect patterns.
- Preprocess wafer map images for model training.
- Explore traditional machine learning approaches.
- Develop and evaluate a CNN classification model.
- Build an interactive prediction application using Streamlit.

## Dataset
**WM-811K Wafer Map Dataset**

Source: [Kaggle – WM-811K Wafer Map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

- Original records: 811,457
- Labeled records retained: 172,950
- Training records: 54,355
- Testing records: 118,595
- Defect categories: 9

## Defect Categories
1. Center
2. Donut
3. Edge-Loc
4. Edge-Ring
5. Loc
6. Near-full
7. Random
8. Scratch
9. none (normal wafer)

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras
- Streamlit

## Project Workflow
1. Dataset loading and exploration.
2. Data cleaning and preprocessing.
3. Wafer map resizing to 32 × 32 pixels.
4. Traditional machine learning model development.
5. CNN model architecture design and training.
6. Model evaluation using accuracy, precision, recall and F1-score.
7. Interactive wafer defect prediction using Streamlit.

## CNN Architecture
- Input: 32 × 32 × 1
- Convolutional layer (32 filters)
- Max pooling
- Convolutional layer (64 filters)
- Max pooling
- Convolutional layer (128 filters)
- Flatten layer
- Dense layer (128 neurons)
- Dropout (0.5)
- Output layer (9 classes, Softmax)

## CNN Model Results
- Test Accuracy: 53.45%
- Test Loss: 0.9835
- Macro F1-score: 0.4953
- Macro Recall: 0.63

**Note:** The model is an experimental prototype. Performance varies across defect categories, and some minority classes need further improvement.

## Application
An interactive Streamlit application allows users to upload a wafer map in `.npy` format and receive a predicted defect category with a confidence score.

## Project Structure

```text
AI-Wafer-Defect-Classification/
├── main.py
├── predict.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The dataset and trained model files are not included in this public repository. Users must obtain the dataset separately and generate the model by running the training script.

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR-USERNAME/AI-Wafer-Defect-Classification.git
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset
Download the WM-811K dataset from Kaggle and place the required dataset file in the project dataset folder.

### 4. Train the model
```bash
python main.py
```

### 5. Run the Streamlit application
```bash
streamlit run app.py
```

## Future Improvements
- Improve classification of minority defect classes.
- Experiment with data augmentation and class balancing.
- Tune CNN architecture and hyperparameters.
- Explore explainable AI techniques for wafer defect analysis.

## Author
**Your Name**

B.Tech – Electronics Engineering (VLSI Design and Technology)

Interested in Semiconductor Technology, VLSI Design, and SoC Verification.
