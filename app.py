import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(page_title="E-commerce Product Category Predictor 🛒", layout="wide")

# ---------------------------
# SIDEBAR INFO
# ---------------------------
st.sidebar.title("📌 Project Info")
st.sidebar.markdown("""
**Project Title:**  
Machine Learning: Concepts & Applications – E-commerce Product Category Prediction  

**Objectives:**  
- Automate product categorization  
- Apply ML concepts (TF-IDF, Naive Bayes)  
- Improve e-commerce catalog management  

**Dataset Used:**  
- Product dataset with 20,000+ products
- 203 unique categories
- Product names and categories  

**ML Concepts Used:**  
- TF-IDF Vectorization  
- Naive Bayes Classification  
- Train-Test Split  
- Model Evaluation (Accuracy, Confusion Matrix)
""")

st.sidebar.info("👨‍💻 Developed as part of Capstone Project")

# ---------------------------
# MAIN TITLE
# ---------------------------
st.title("🛒 E-commerce Product Category Prediction")
st.markdown("*An ML-powered app to classify products into categories.*")

# ---------------------------
# LOAD DATA
# ---------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("product_datas (1).csv")
        return df
    except FileNotFoundError:
        st.error("Dataset file 'product_datas (1).csv' not found. Please make sure the file is in the same directory as the app.")
        return None

@st.cache_data
def train_model(df):
    # Clean the data
    df_clean = df.dropna()
    X = df_clean["product_name"].astype(str)
    y = df_clean["product_category"]
    
    # Filter out categories with less than 2 samples for stratification
    category_counts = y.value_counts()
    valid_categories = category_counts[category_counts >= 2].index
    
    # Filter data to only include categories with at least 2 samples
    mask = y.isin(valid_categories)
    X_filtered = X[mask]
    y_filtered = y[mask]
    
    if len(valid_categories) == 0:
        st.error("No categories have enough samples for training. Need at least 2 samples per category.")
        return None, None, None, None
    
    # Split the data with stratification for valid categories
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, 
            test_size=0.2, 
            random_state=42, 
            stratify=y_filtered
        )
    except ValueError:
        # Fallback to non-stratified split if stratification still fails
        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, 
            test_size=0.2, 
            random_state=42
        )
    
    # Create and train the model
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english", 
            max_features=5000, 
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    return model, X_test, y_test, y_pred

# Load data
df = load_data()

if df is not None:
    # Display dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Products", f"{len(df):,}")
    with col2:
        st.metric("Categories", df['product_category'].nunique())
    with col3:
        st.metric("Data Quality", f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%")
    
    # Train model
    with st.spinner("Training ML model..."):
        model, X_test, y_test, y_pred = train_model(df)
    
    # Check if model training was successful
    if model is None:
        st.stop()
    
    st.success("✅ Model trained successfully!")
    
    # Display model metrics
    acc = accuracy_score(y_test, y_pred)
    st.info(f"🎯 Model Accuracy: {acc*100:.2f}%")
    
    # ---------------------------
    # TABS (Single, Batch, Insights, Data)
    # ---------------------------
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Single Prediction", "📂 Batch Prediction", "📊 Model Insights", "📋 Dataset Overview"])
    
    # ---- Tab 1: Single Prediction ----
    with tab1:
        st.subheader("🔍 Single Product Prediction")
        product_input = st.text_area("Enter product name/description:", placeholder="e.g., Women's Cotton T-shirt")
        
        if st.button("Predict Category", type="primary"):
            if product_input.strip():
                try:
                    prediction = model.predict([product_input])[0]
                    confidence_scores = model.predict_proba([product_input])[0]
                    max_confidence = max(confidence_scores)
                    
                    st.success(f"**Predicted Category:** {prediction}")
                    st.info(f"**Confidence Score:** {max_confidence:.2%}")
                    
                    # Show top 3 predictions
                    top_categories = model.classes_[np.argsort(confidence_scores)[-3:][::-1]]
                    top_scores = sorted(confidence_scores, reverse=True)[:3]
                    
                    st.subheader("Top 3 Predictions:")
                    for i, (cat, score) in enumerate(zip(top_categories, top_scores)):
                        st.write(f"{i+1}. **{cat}** - {score:.2%}")
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
            else:
                st.warning("Please enter a valid product description.")
    
    # ---- Tab 2: Batch Prediction ----
    with tab2:
        st.subheader("📂 Batch Prediction with CSV")
        uploaded_file = st.file_uploader("Upload a CSV file with 'product_name' column", type=["csv"])
        
        if uploaded_file:
            try:
                batch_df = pd.read_csv(uploaded_file)
                if "product_name" in batch_df.columns:
                    st.write("Preview of uploaded data:")
                    st.dataframe(batch_df.head())
                    
                    if st.button("Generate Predictions"):
                        with st.spinner("Generating predictions..."):
                            try:
                                batch_df["Predicted_Category"] = model.predict(batch_df["product_name"].astype(str))
                                
                                # Calculate confidence scores
                                confidence_scores = model.predict_proba(batch_df["product_name"].astype(str))
                                batch_df["Confidence_Score"] = [f"{max(scores):.2%}" for scores in confidence_scores]
                                
                                st.success("Predictions generated successfully!")
                                st.dataframe(batch_df)
                                
                                # Download button
                                csv_out = batch_df.to_csv(index=False).encode("utf-8")
                                st.download_button("📥 Download Predictions", csv_out, "predictions.csv", "text/csv")
                            except Exception as e:
                                st.error(f"Error generating predictions: {str(e)}")
                else:
                    st.error("CSV must have a column named 'product_name'.")
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    # ---- Tab 3: Model Insights ----
    with tab3:
        st.subheader("📊 Model Performance Insights")
        
        # Accuracy metric
        acc = accuracy_score(y_test, y_pred)
        st.metric("Model Accuracy", f"{acc*100:.2f}%")
        
        # Classification Report
        st.markdown("### Classification Report")
        try:
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report).transpose()
            # Round numerical columns
            numerical_cols = ['precision', 'recall', 'f1-score', 'support']
            for col in numerical_cols:
                if col in report_df.columns:
                    report_df[col] = report_df[col].round(3)
            st.dataframe(report_df)
        except Exception as e:
            st.error(f"Error generating classification report: {str(e)}")
        
        # Confusion Matrix (for top categories only to avoid overcrowding)
        st.markdown("### Confusion Matrix (Top 10 Categories)")
        try:
            top_categories = df['product_category'].value_counts().head(10).index
            
            # Filter test data for top categories
            mask = pd.Series(y_test).isin(top_categories)
            y_test_filtered = pd.Series(y_test)[mask]
            y_pred_filtered = pd.Series(y_pred)[mask]
            
            if len(y_test_filtered) > 0:
                cm = confusion_matrix(y_test_filtered, y_pred_filtered, labels=top_categories)
                
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
                           xticklabels=top_categories, yticklabels=top_categories, ax=ax)
                plt.xlabel("Predicted")
                plt.ylabel("Actual")
                plt.xticks(rotation=45, ha='right')
                plt.yticks(rotation=0)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.warning("No data available for top categories confusion matrix.")
        except Exception as e:
            st.error(f"Error generating confusion matrix: {str(e)}")
        
        # Feature importance (most discriminative words)
        st.markdown("### Most Important Features (Words)")
        try:
            tfidf = model.named_steps['tfidf']
            nb = model.named_steps['nb']
            feature_names = tfidf.get_feature_names_out()
            
            # Get top features for top categories
            top_5_categories = df['product_category'].value_counts().head(5).index
            
            for category in top_5_categories:
                if category in nb.classes_:
                    category_idx = list(nb.classes_).index(category)
                    top_features_idx = nb.feature_log_prob_[category_idx].argsort()[-10:][::-1]
                    top_features = [feature_names[i] for i in top_features_idx]
                    
                    st.write(f"**{category}:** {', '.join(top_features)}")
        except Exception as e:
            st.error(f"Error extracting feature importance: {str(e)}")
    
    # ---- Tab 4: Dataset Overview ----
    with tab4:
        st.subheader("📋 Dataset Overview")
        
        # Sample data
        st.markdown("### Sample Data")
        st.dataframe(df.head(10))
        
        # Category distribution
        st.markdown("### Category Distribution (Top 15)")
        try:
            category_counts = df['product_category'].value_counts().head(15)
            
            fig, ax = plt.subplots(figsize=(12, 6))
            category_counts.plot(kind='bar', ax=ax, color='skyblue')
            plt.title("Top 15 Product Categories")
            plt.xlabel("Category")
            plt.ylabel("Count")
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error creating category distribution chart: {str(e)}")
        
        # Data statistics
        st.markdown("### Data Statistics")
        try:
            st.write(f"- **Total products:** {len(df):,}")
            st.write(f"- **Unique categories:** {df['product_category'].nunique()}")
            st.write(f"- **Average product name length:** {df['product_name'].str.len().mean():.1f} characters")
            st.write(f"- **Most common category:** {df['product_category'].mode()[0]} ({df['product_category'].value_counts().iloc[0]} products)")
            
            # Additional statistics
            st.write(f"- **Categories with single product:** {sum(df['product_category'].value_counts() == 1)}")
            st.write(f"- **Categories with 2+ products:** {sum(df['product_category'].value_counts() >= 2)}")
        except Exception as e:
            st.error(f"Error calculating statistics: {str(e)}")

else:
    st.error("Unable to load the dataset. Please check if 'product_datas (1).csv' exists in the current directory.")
    st.info("You can upload your own dataset using the file uploader in the sidebar once the main dataset is available.")