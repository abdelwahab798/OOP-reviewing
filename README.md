# Breast Cancer Classification - OOP ML Pipeline

This project represents **my first step to grow my skills in MLOps**.  
Unlike simple experiments in Jupyter Notebook, this project is designed as a structured, object-oriented **AI system** that is easy to maintain, expand, and integrate into more complex workflows.

---

## Project Overview

The main goal of this project is not only to train a machine learning model, but also to **establish a clean, scalable, and production-ready workflow**.  
I structured the project using **Object-Oriented Programming (OOP)** principles to separate responsibilities and prepare the foundation for a real AI system.

This project is also version-controlled using **Git**, which allows me to save different versions of the code and push the project to **GitHub** for collaboration and portfolio purposes.

---

## Project Structure

- **`data.py`**  
  Responsible for loading the dataset and splitting it into training and testing sets. This separates data handling from the ML pipeline.

- **`pipeline.py`**  
  Implements a reusable ML pipeline:
  - Preprocessing (Standard Scaling)
  - Model Training (Logistic Regression by default)
  - Prediction and Probability Estimation  
  The pipeline enforces proper workflow: predictions cannot be made before the model is fitted.

- **`main.py`**  
  Connects all components to demonstrate usage. Shows how the system can be executed as a standalone application.

---

## Design Philosophy

- **Scalable:** Components are modular, allowing easy addition of new models, preprocessing steps, or datasets.
- **Maintainable:** Each class handles a specific responsibility, making the system easier to understand and debug.
- **Production-ready mindset:** Although this is an early project, the structure mirrors real-world MLOps pipelines, preparing the system for deployment in the future.

---

## Next Steps

Future improvements may include:

- Refactoring class names and structure for clarity
- Adding configuration files for parameters and models
- Implementing logging and tracking
- Preparing the system to serve as an API or integrate into a production environment

---
