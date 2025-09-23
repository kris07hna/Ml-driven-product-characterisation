# E-commerce Product Category Predictor 🛒

A machine learning-powered Streamlit web application that automatically predicts product categories for e-commerce product names using TF-IDF vectorization and Naive Bayes classification.

## 🚀 Features

- **Single Product Prediction**: Enter a product name and get instant category prediction with confidence scores
- **Batch Processing**: Upload CSV files for bulk product categorization
- **Model Insights**: Comprehensive performance metrics, confusion matrix, and feature analysis
- **Interactive Visualizations**: Data distribution charts and model performance visualizations
- **Professional UI**: Clean, responsive interface with intuitive navigation

## 📊 Machine Learning Pipeline

- **Text Preprocessing**: TF-IDF vectorization with n-gram analysis
- **Classification Algorithm**: Multinomial Naive Bayes with optimized hyperparameters
- **Model Validation**: Train-test split with stratification and comprehensive evaluation metrics
- **Feature Engineering**: Automatic handling of text data with stop words removal

## 🛠️ Installation & Setup

### Local Development

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ml-driven-product-characterisation
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare your dataset**
   - Place your CSV file as `product_datas (1).csv` in the project root
   - Ensure it has columns: `product_name` and `product_category`

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Access the application**
   - Open your browser and go to `http://localhost:8501`

## 📋 Dataset Requirements

Your CSV file should have the following structure:

| product_name | product_category |
|--------------|------------------|
| Women's Cotton T-shirt | Clothing |
| Wooden Coffee Table | Furniture |
| Samsung Galaxy Phone | Electronics |

**Requirements:**
- Minimum 2 products per category for proper model training
- UTF-8 encoded CSV file
- No missing values in required columns

## 🎯 Model Performance

The application provides detailed model insights including:
- **Accuracy Metrics**: Overall classification accuracy
- **Confusion Matrix**: Visual representation of prediction performance
- **Classification Report**: Precision, recall, and F1-scores per category
- **Feature Importance**: Most discriminative words for each category

## 🚀 Deployment Guide

### Streamlit Community Cloud

1. Push your code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Deploy with one click

## 📄 License

MIT License
