## Heart Failure Prediction using MLP Neural Network (Streamlit Web App)
#### This project implements a Multi-Layer Perceptron (MLP) classification model trained on the Heart Failure Clinical Records dataset. A Streamlit web application is provided to run predictions locally using the trained model.

#### Description

Target variable: DEATH_EVENT

Input features: All remaining clinical variables

Model type: Multi-Layer Perceptron (MLP) implemented with TensorFlow/Keras

Preprocessing: StandardScaler normalization

Training: 80/20 train-validation split with class weight balancing

Deployment: Local Streamlit web app for interactive prediction

#### Setup Instructions
1. Create Conda Environment
conda create -n heartml python=3.10 -y
conda activate heartml

2. Install Dependencies
pip install -r requirements.txt

3. Train the Model
python train_heart_mlp.py


This generates the trained model and preprocessing artifacts inside the models/ directory.

4. Run the Streamlit Web App
streamlit run heart_app.py


Open the local URL shown in the terminal (typically http://localhost:8501
).

#### Features

Form-based input for all patient variables

Prediction of probability for the DEATH_EVENT outcome

Visualization of training curves (loss and accuracy)

Clean and simple interface suitable for academic demonstration

#### Dataset

Heart Failure Clinical Records Dataset
Source: Public dataset available through Kaggle and UCI Machine Learning Repository
