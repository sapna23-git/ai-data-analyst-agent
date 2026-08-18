import tempfile
import csv
import streamlit as st
import pandas as pd
from agno.agent import Agent
from agno.models.google import Gemini
from agno.tools.duckdb import DuckDbTools
from agno.tools.pandas import PandasTools

# Page configuration
st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

# Function to preprocess and save the uploaded file
def preprocess_and_save(file):
    try:
        # Read the uploaded file into a DataFrame
        if file.name.endswith('.csv'):
            df = pd.read_csv(file, encoding='utf-8', na_values=['NA', 'N/A', 'missing'])
        elif file.name.endswith('.xlsx'):
            df = pd.read_excel(file, na_values=['NA', 'N/A', 'missing'])
        else:
            st.error("Unsupported file format. Please upload a CSV or Excel file.")
            return None, None, None
        
        # Parse dates and numeric columns
        for col in df.columns:
            if 'date' in col.lower():
                df[col] = pd.to_datetime(df[col], errors='coerce')
            elif df[col].dtype == 'object':
                try:
                    df[col] = pd.to_numeric(df[col])
                except (ValueError, TypeError):
                    # Keep as is if conversion fails
                    pass
        
        # Create a temporary file to save the preprocessed data
        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as temp_file:
            temp_path = temp_file.name
            # Save the DataFrame to the temporary CSV file with quotes around string fields
            df.to_csv(temp_path, index=False, quoting=csv.QUOTE_ALL)
        
        return temp_path, df.columns.tolist(), df  # Return the DataFrame as well
    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None, None, None

# Streamlit app
st.title("📊 AI Data Analyst")
st.caption("Upload your dataset, explore insights, visualize trends, and ask questions using AI.")

# Sidebar for API keys
# Sidebar for API keys
with st.sidebar:
    st.header("API Keys")
    gemini_key = st.text_input("Enter your Gemini API key:", type="password")

    if gemini_key:
        st.session_state.gemini_key = gemini_key
        st.success("API key saved!")
    else:
        st.warning("Please enter your Gemini API key to proceed.")


# File upload widget
uploaded_file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

# File size validation
if uploaded_file is not None:
    file_size_mb = uploaded_file.size / (1024 * 1024)

    if file_size_mb > 50:
        st.error("❌ File is too large. Please upload a file smaller than 50 MB.")
        st.stop()
        
if uploaded_file is not None and "gemini_key" in st.session_state:
    # Preprocess and save the uploaded file
    temp_path, columns, df = preprocess_and_save(uploaded_file)
    
    if temp_path and columns and df is not None:

        # Validate uploaded dataset
        if df.empty:
            st.error("❌ The uploaded file contains no data.")
            st.stop()
       
        # Dataset overview
        st.subheader("📊 Dataset Overview")

        st.header("🔎 Explore Your Data")
    
        # Department Filter
        st.subheader("🔎 Filter Data")

        if "Department" in df.columns:
            departments = ["All"] + sorted(df["Department"].dropna().unique().tolist())

            selected_department = st.selectbox(
                "Select Department",
                departments
            )

            if selected_department == "All":
               filtered_df = df.copy()
            else:
                filtered_df = df[df["Department"] == selected_department]
        else:
            filtered_df = df.copy()

        # Age Range Filter
        if "Age" in filtered_df.columns:
           min_age = int(filtered_df["Age"].min())
           max_age = int(filtered_df["Age"].max())

           if min_age < max_age:
                selected_age_range = st.slider(
                    "Select Age Range",
                    min_value=min_age,
                    max_value=max_age,
                    value=(min_age, max_age)
                )

                filtered_df = filtered_df[
                    filtered_df["Age"].between(
                    selected_age_range[0],
                    selected_age_range[1]
                    )
                ]   

        # Display filtered data
        st.write("Uploaded Data:")
        st.dataframe(filtered_df, use_container_width=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Rows", df.shape[0])

        with col2:
            st.metric("Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())  # Use st.dataframe for an interactive table

        # Data Quality Report
        st.subheader("🔍 Data Quality Report")

        quality_report = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str),
            "Missing Values": df.isnull().sum(),
            "Unique Values": df.nunique()
        })

        st.dataframe(quality_report, use_container_width=True)
        # Display the columns of the uploaded data
        st.write("Uploaded columns:", columns)

        st.header("📊 Data Visualizations")
        # Data Visualization
        st.subheader("📈 Average Salary by Department")

        if "Department" in filtered_df.columns and "Salary" in filtered_df.columns:
           avg_salary = filtered_df.groupby("Department")["Salary"].mean()
           st.bar_chart(avg_salary)
   
        else:
            st.info("Salary and Department columns are required for this chart.")

        # Salary Distribution
        st.subheader("📊 Salary Distribution")

        if "Salary" in df.columns:
            salary_data = filtered_df["Salary"].dropna()

            if len(salary_data) > 1:
               hist_data = pd.cut(
               salary_data,
               bins=5
               ).value_counts().sort_index()

               hist_data.index = hist_data.index.astype(str)

               st.bar_chart(hist_data)
            else:
                st.info("Not enough salary data to create a histogram.")
        else:
            st.info("Salary column is required for this visualization.")

        # Age Distribution
        st.subheader("👥 Age Distribution")

        if "Age" in df.columns:
            age_data = filtered_df["Age"].dropna()

            if len(age_data) > 1:
               age_hist = pd.cut(age_data, bins=5).value_counts().sort_index()
               age_hist.index = age_hist.index.astype(str)

               st.bar_chart(age_hist)
            else:
                st.info("Not enough age data to create a distribution chart.")
        else:
            st.info("Age column is required for this visualization.")

        # Employee Count by Department
        st.subheader("👥 Employee Count by Department")

        if "Department" in df.columns:
           department_count = filtered_df["Department"].value_counts()

           st.bar_chart(department_count)
        else:
            st.info("Department column is required for this visualization.")
        
        # Initialize DuckDbTools
        duckdb_tools = DuckDbTools()
        
        # Load the CSV file into DuckDB as a table
        duckdb_tools.load_local_csv_to_table(
            path=temp_path,
            table="uploaded_data",
        )
        
        # Initialize the Agent with DuckDB and Pandas tools
        data_analyst_agent = Agent(
             model=Gemini(
                 id="gemini-3.5-flash-lite",
                 api_key=st.session_state.gemini_key
            ),
            tools=[duckdb_tools, PandasTools()],
           system_message="""
           You are an expert data analyst.

           Use the 'uploaded_data' table to answer user questions.

           Instructions:
           - Generate SQL queries using DuckDB tools when needed.
           - Give clear and concise answers. 
           - Use accurate calculations from the uploaded data.
           - When the user asks for comparisons, trends, distributions, averages, counts, or other analysis that could benefit from a chart, mention that a visualization would be useful.
           - Do not invent data.
           - Base your answers only on the uploaded dataset.
           """,
            markdown=True,
        )
        
        # Initialize code storage in session state
        if "generated_code" not in st.session_state:
            st.session_state.generated_code = None

        st.header("🤖 AI Analysis")
        # AI Dataset Summary
        st.subheader("🤖 AI Dataset Summary")

        if st.button("Generate AI Summary"):
            with st.spinner("Analyzing your dataset..."):
                summary_prompt = f"""
Analyze the uploaded dataset and provide a concise, accurate summary.

Dataset columns: {columns}
Number of rows: {df.shape[0]}
Number of columns: {df.shape[1]}
Missing values: {df.isnull().sum().sum()}

Provide the following sections:

### 1. Dataset Overview
Briefly describe the dataset.

### 2. Numerical Insights
Mention important statistics such as averages, minimums, maximums, and useful comparisons.

### 3. Categorical Insights
Mention important patterns, counts, or distributions in categorical columns.

### 4. Data Quality
Mention missing values or other obvious data-quality issues.

IMPORTANT FORMATTING RULES:
- Use simple Markdown.
- Use bullet points.
- Use plain numbers such as 50000 or 71500.
- Do not use LaTeX.
- Do not use special mathematical symbols.
- Do not put asterisks inside numbers.
- Keep the response concise and easy to read.
"""

                summary_response = data_analyst_agent.run(summary_prompt)
                if hasattr(summary_response, "content"):
                    summary_content = summary_response.content
                else:
                    summary_content = str(summary_response)

                st.markdown(summary_content)

                st.download_button(
                    label="📥 Download AI Summary",
                    data=summary_content,
                    file_name="ai_dataset_summary.txt",
                    mime="text/plain"
                )
               
        # Main query input widget
        user_query = st.text_area("Ask a query about the data:")
        
        
        # Add info message about terminal output
        st.info("💡 Check your terminal for a clearer output of the agent's response")
        
        if st.button("Submit Query"):
            if user_query.strip() == "":
                st.warning("Please enter a query.")
            else:
                try:
                    # Show loading spinner while processing
                    with st.spinner('Processing your query...'):
                        # Get the response from the agent
                        response = data_analyst_agent.run(user_query)

                        # Extract the content from the response object
                        if hasattr(response, 'content'):
                            response_content = response.content
                        else:
                            response_content = str(response)

                    # Display the response in Streamlit
                    st.markdown(response_content)
                    # Generate visualization for salary comparison queries
                    if (
                        "salary" in user_query.lower()
                        and "department" in user_query.lower()
                        and ("average" in user_query.lower() or "avg" in user_query.lower())
                    ):
                        chart_data = (
                            df.groupby("Department")["Salary"]
                            .mean()
                            .sort_values(ascending=False)
                        )

                        st.subheader("📊 Salary Comparison")
                        st.bar_chart(chart_data)
                
                except Exception as e:
                    st.error("❌ Unable to analyze your query.")
                    st.info(
                        "Please check your Gemini API key, make sure your dataset is valid, "
                        "or try asking your question in a different way."
                    )    
               