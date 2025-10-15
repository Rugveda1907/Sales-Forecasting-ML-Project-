import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Superstore Sales Forecast",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Superstore Sales Forecasting Dashboard</h1>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; margin-bottom: 2rem;'>
    <p style='font-size: 1.2rem; color: #555;'>
    Advanced machine learning platform for sales forecasting and business intelligence
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("Data Status")

@st.cache_data
def load_data():
    base_path = "C:/Users/ADMIN/OneDrive/Desktop/ML/ml project"
    data_dir = os.path.join(base_path, 'data')
    
    files_to_check = {
        'Monthly Data': 'monthly_sales_processed.csv',
        'Future Forecast': 'future_forecast.csv', 
        'Model Metrics': 'model_performance.csv',
        'Business Insights': 'business_insights.csv',
        'Final Predictions': 'final_predictions.csv'
    }
    
    existing_files = {}
    missing_files = []
    
    for file_desc, filename in files_to_check.items():
        file_path = os.path.join(data_dir, filename)
        if os.path.exists(file_path):
            existing_files[file_desc] = file_path
            st.sidebar.success(f"{file_desc}")
        else:
            missing_files.append(file_desc)
            st.sidebar.error(f"{file_desc}")
    
    monthly_data = None
    future_forecast = None
    model_metrics = None
    business_insights = None
    final_predictions = None
    
    try:
        if 'Monthly Data' in existing_files:
            monthly_data = pd.read_csv(existing_files['Monthly Data'], 
                                     index_col='Order Date', parse_dates=True)
        
        if 'Future Forecast' in existing_files:
            future_forecast = pd.read_csv(existing_files['Future Forecast'],
                                        index_col='Date', parse_dates=True)
        
        if 'Model Metrics' in existing_files:
            model_metrics = pd.read_csv(existing_files['Model Metrics'])
        
        if 'Business Insights' in existing_files:
            business_insights = pd.read_csv(existing_files['Business Insights'])
        
        if 'Final Predictions' in existing_files:
            final_predictions = pd.read_csv(existing_files['Final Predictions'],
                                          index_col='Date', parse_dates=True)
            
    except Exception as e:
        st.sidebar.error(f"Error loading files: {e}")
    
    return monthly_data, future_forecast, model_metrics, business_insights, final_predictions, missing_files

monthly_data, future_forecast, model_metrics, business_insights, final_predictions, missing_files = load_data()

if missing_files:
    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
    st.warning(f"Missing Files: {', '.join(missing_files)}")
    st.markdown("""
    To generate missing files, please run:
    1. Notebook 02: Feature Engineering
    2. Notebook 03: Model Training  
    3. Notebook 04: Model Evaluation
    """)
    st.markdown('</div>', unsafe_allow_html=True)

if monthly_data is not None:
    st.markdown("## Executive Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = monthly_data['Sales'].sum()
        st.metric("Total Historical Sales", f"${total_sales:,.0f}")
    
    with col2:
        if business_insights is not None:
            accuracy = business_insights['model_accuracy'].iloc[0]
            st.metric("Model Accuracy", f"{accuracy:.1f}%")
        else:
            if final_predictions is not None:
                mape = np.mean(np.abs((final_predictions['Actual'] - final_predictions['Predicted']) / final_predictions['Actual'])) * 100
                accuracy = 100 - mape
                st.metric("Model Accuracy", f"{accuracy:.1f}%")
            else:
                st.metric("Model Accuracy", "Run Notebook 04")
    
    with col3:
        if business_insights is not None:
            growth = business_insights['projected_growth'].iloc[0]
            st.metric("12-Month Growth", f"{growth:+.1f}%")
        elif future_forecast is not None and monthly_data is not None:
            current_sales = monthly_data['Sales'].iloc[-1]
            future_peak = future_forecast['Predicted_Sales'].max()
            growth = ((future_peak - current_sales) / current_sales) * 100
            st.metric("Estimated Growth", f"{growth:+.1f}%")
        else:
            st.metric("Growth Forecast", "Run Notebook 04")
    
    with col4:
        avg_monthly = monthly_data['Sales'].mean()
        st.metric("Avg Monthly Sales", f"${avg_monthly:,.0f}")

    tab_names = ["Sales Trends", "Forecasting", "Performance", "Insights"]
    
    available_tabs = []
    if monthly_data is not None:
        available_tabs.append(tab_names[0])
    if future_forecast is not None:
        available_tabs.append(tab_names[1])
    if model_metrics is not None or final_predictions is not None:
        available_tabs.append(tab_names[2])
    available_tabs.append(tab_names[3])
    
    tabs = st.tabs(available_tabs)

    if "Sales Trends" in available_tabs:
        with tabs[available_tabs.index("Sales Trends")]:
            st.subheader("Historical Sales Analysis")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.plot(monthly_data.index, monthly_data['Sales'], 
                       linewidth=2.5, color='#1f77b4', alpha=0.8)
                ax.set_title('Historical Sales Trend', fontweight='bold')
                ax.set_ylabel('Sales ($)')
                ax.grid(True, alpha=0.3)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                plt.xticks(rotation=45)
                st.pyplot(fig)
            
            with col2:
                st.subheader("Seasonal Patterns")
                
                monthly_data_copy = monthly_data.copy()
                monthly_data_copy['Month'] = monthly_data_copy.index.month
                monthly_avg = monthly_data_copy.groupby('Month')['Sales'].mean()
                
                fig2, ax2 = plt.subplots(figsize=(8, 4))
                monthly_avg.plot(kind='bar', ax=ax2, color='skyblue', edgecolor='black', alpha=0.7)
                ax2.set_title('Average Sales by Month', fontweight='bold')
                ax2.set_xlabel('Month')
                ax2.set_ylabel('Average Sales ($)')
                ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                plt.xticks(rotation=0)
                st.pyplot(fig2)
                
                best_month = monthly_avg.idxmax()
                st.info(f"Peak Season: Month {best_month}")

    if "Forecasting" in available_tabs:
        with tabs[available_tabs.index("Forecasting")]:
            st.subheader("Sales Forecasting")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(12, 6))
                
                ax.plot(monthly_data.index, monthly_data['Sales'], 
                       label='Historical Data', color='#1f77b4', linewidth=2.5)
                
                if future_forecast is not None:
                    ax.plot(future_forecast.index, future_forecast['Predicted_Sales'], 
                           label='Future Forecast', color='#ff7f0e', linewidth=2.5, linestyle='--')
                
                ax.set_title('Sales Forecast', fontweight='bold')
                ax.set_ylabel('Sales ($)')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
                plt.xticks(rotation=45)
                st.pyplot(fig)
            
            with col2:
                st.subheader("Forecast Details")
                if future_forecast is not None:
                    display_df = future_forecast.copy()
                    display_df['Predicted_Sales'] = display_df['Predicted_Sales'].apply(lambda x: f"${x:,.0f}")
                    st.dataframe(display_df)
                    
                    total_forecast = future_forecast['Predicted_Sales'].sum()
                    avg_forecast = future_forecast['Predicted_Sales'].mean()
                    
                    st.metric("Total Forecast (12 months)", f"${total_forecast:,.0f}")
                    st.metric("Average Monthly Forecast", f"${avg_forecast:,.0f}")
                else:
                    st.info("Run Notebook 04 to generate forecasts")

    if "Performance" in available_tabs:
        with tabs[available_tabs.index("Performance")]:
            st.subheader("Model Performance")
            
            if model_metrics is not None:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Performance Metrics")
                    for _, row in model_metrics.iterrows():
                        if row['Metric'] in ['MAE', 'RMSE']:
                            st.metric(row['Metric'], f"${row['Value']:,.0f}")
                        elif row['Metric'] == 'MAPE':
                            st.metric(row['Metric'], f"{row['Value']:.1f}%")
                        elif row['Metric'] == 'R2_Score':
                            st.metric(row['Metric'], f"{row['Value']:.3f}")
                        elif row['Metric'] == 'Accuracy':
                            st.metric(row['Metric'], f"{row['Value']:.1f}%")
                
                with col2:
                    st.markdown("### Prediction Analysis")
                    if final_predictions is not None:
                        fig, ax = plt.subplots(figsize=(10, 4))
                        ax.plot(final_predictions.index, final_predictions['Actual'], 
                               label='Actual', marker='o')
                        ax.plot(final_predictions.index, final_predictions['Predicted'], 
                               label='Predicted', marker='s')
                        ax.set_title('Actual vs Predicted Sales')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        st.pyplot(fig)
            else:
                st.info("Run Notebook 04 to see model performance metrics")

    with tabs[available_tabs.index("Insights")]:
        st.subheader("Business Insights & Recommendations")
        
        if business_insights is not None:
            insights = business_insights.iloc[0]
            
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.markdown(f"""
            Key Findings:
            - Model Accuracy: {insights['model_accuracy']:.1f}%
            - Peak Season: Month {int(insights['peak_season_month'])}
            - Projected Growth: {insights['projected_growth']:+.1f}%
            - Confidence Level: {insights['forecast_confidence']}
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="warning-box">', unsafe_allow_html=True)
            st.markdown("""
            Basic Insights from Available Data:
            - Run Notebook 04 for comprehensive business insights
            - Current data shows historical sales patterns
            - Forecasting capabilities available after model evaluation
            """)
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("""
        Strategic Recommendations:
        
        Inventory Management:
        - Increase stock before peak seasons
        - Optimize safety stock levels
        - Reduce inventory in low-season months
        
        Financial Planning:
        - Use forecasts for budget allocation
        - Set realistic sales targets
        - Monitor actual vs predicted performance
        
        Operational Strategy:
        - Focus marketing on high-growth periods
        - Retrain model quarterly with new data
        - Implement data-driven decision making
        """)

else:
    st.error("""
    No Data Available
    
    The dashboard cannot load the required data files. Please ensure:
    
    1. All notebooks have been run completely in this order:
       - 01_eda_analysis.ipynb
       - 02_feature_engineering.ipynb 
       - 03_model_training.ipynb
       - 04_model_evaluation.ipynb
    
    2. Data files are generated in the correct location:
       - C:/Users/ADMIN/OneDrive/Desktop/ML/ml project/data/
    
    3. Check the sidebar for specific missing files
    """)

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>Superstore Sales Forecasting System</strong></p>
    <p>Built with Python, Machine Learning, and Streamlit</p>
    <p><em>Professional Analytics Dashboard</em></p>
</div>
""", unsafe_allow_html=True)