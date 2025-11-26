import streamlit as st
import pandas as pd
import os
import html
from dotenv import load_dotenv
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
from lida import Manager, TextGenerationConfig
import base64
from io import BytesIO
from PIL import Image

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI-Powered Data Analysis & Visualization",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #0066cc;
        color: white;
        font-weight: bold;
        padding: 0.5rem 1rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background-color: #0052a3;
    }
    .upload-section {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .response-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #0066cc;
        margin: 1rem 0;
    }
    .chart-container {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'lida_manager' not in st.session_state:
    st.session_state.lida_manager = None
if 'current_query' not in st.session_state:
    st.session_state.current_query = None
if 'current_response' not in st.session_state:
    st.session_state.current_response = None


def initialize_lida():
    """Initialize LIDA Manager"""
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        model_name = os.getenv("MODEL_NAME", "gpt-4o")

        lida = Manager(text_gen=None)  # Will use default OpenAI
        textgen_config = TextGenerationConfig(
            n=1,
            temperature=0.2,
            model=model_name,
            use_cache=True
        )
        return lida, textgen_config
    except Exception as e:
        st.error(f"Error initializing LIDA: {str(e)}")
        return None, None


def initialize_langchain_agent(df):
    """Initialize LangChain Pandas DataFrame Agent"""
    try:
        api_key = os.getenv("OPENAI_API_KEY")
        model_name = os.getenv("MODEL_NAME", "gpt-4o")

        if not api_key:
            st.error("OPENAI_API_KEY not found in .env file")
            return None

        llm = ChatOpenAI(
            temperature=0,
            model=model_name,
            openai_api_key=api_key
        )

        # Custom prefix to ensure the agent executes code and returns results
        prefix = """
You are working with a pandas dataframe in Python. The name of the dataframe is `df`.
You should use the tools below to answer the question posed by the user.

IMPORTANT: You must ALWAYS execute Python code to get actual results. 
- DO NOT just explain what code to run
- DO NOT return code snippets without executing them
- ALWAYS use the python_repl_ast tool to execute code and get actual output
- Return the actual data/results, not just explanations

After executing the code, provide a brief explanation of the results if helpful.
"""

        agent = create_pandas_dataframe_agent(
            llm,
            df,
            verbose=True,
            agent_type="openai-tools",
            allow_dangerous_code=True,
            prefix=prefix
        )

        return agent
    except Exception as e:
        st.error(f"Error initializing agent: {str(e)}")
        return None


def generate_visualizations(lida, textgen_config, df, query, response):
    """Generate charts and infographics using LIDA"""
    try:
        # Create a summary of the data
        summary = lida.summarize(
            df, summary_method="default", textgen_config=textgen_config)

        # Create a context-aware goal that combines the query and response
        context_goal = f"Based on the user's question: '{query}' and the analysis result: '{response}', create visualizations that best represent this insight."

        # Generate visualization goals based on context
        goals = lida.goals(
            summary, n=2, textgen_config=textgen_config, persona=context_goal)

        charts = []
        infographics = []

        # Generate 2 charts
        for i, goal in enumerate(goals[:2]):
            try:
                # Generate visualization code
                visualizations = lida.visualize(
                    summary=summary,
                    goal=goal,
                    textgen_config=textgen_config,
                    library="matplotlib"
                )

                if visualizations and len(visualizations) > 0:
                    # Get the first visualization
                    viz = visualizations[0]
                    charts.append({
                        'goal': goal.question if hasattr(goal, 'question') else f"Visualization {i+1}",
                        'code': viz.code if hasattr(viz, 'code') else "",
                        'raster': viz.raster if hasattr(viz, 'raster') else None
                    })

                    # Generate infographic for this chart
                    if hasattr(viz, 'raster') and viz.raster:
                        infographic = lida.infographics(
                            visualization=viz,
                            n=1,
                            textgen_config=textgen_config,
                            style_prompt="professional business style with modern colors"
                        )

                        if infographic and len(infographic) > 0:
                            infographics.append({
                                'goal': goal.question if hasattr(goal, 'question') else f"Infographic {i+1}",
                                'image': infographic[0]
                            })
            except Exception as e:
                st.warning(f"Could not generate visualization {i+1}: {str(e)}")
                continue

        return charts, infographics

    except Exception as e:
        st.error(f"Error generating visualizations: {str(e)}")
        return [], []


def display_image_from_base64(base64_string, caption=""):
    """Display image from base64 string"""
    try:
        if base64_string:
            # Decode base64 string
            image_bytes = base64.b64decode(base64_string)
            image = Image.open(BytesIO(image_bytes))
            st.image(image, caption=caption, use_container_width=True)
    except Exception as e:
        st.error(f"Error displaying image: {str(e)}")


# Main UI
st.title("📊 AI-Powered Data Analysis & Visualization")
st.markdown("Upload your CSV data, ask questions in natural language, and get insights with automated visualizations!")

# Sidebar for file upload
with st.sidebar:
    st.header("📁 Data Upload")
    uploaded_file = st.file_uploader("Upload CSV File", type=['csv'])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df

            # Initialize agents if not already done
            if st.session_state.agent is None:
                with st.spinner("Initializing AI agents..."):
                    st.session_state.agent = initialize_langchain_agent(df)
                    lida, textgen_config = initialize_lida()
                    st.session_state.lida_manager = lida
                    st.session_state.textgen_config = textgen_config

            st.success(f"✅ File loaded successfully!")
            st.info(f"**Rows:** {len(df)} | **Columns:** {len(df.columns)}")

            with st.expander("Preview Data"):
                st.dataframe(df.head(10))

            with st.expander("Column Info"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Type': df.dtypes.astype(str).values,
                    'Non-Null': df.count().values,
                    'Null': df.isnull().sum().values
                })
                st.dataframe(col_info)

        except Exception as e:
            st.error(f"Error loading file: {str(e)}")

# Main content area
if st.session_state.df is not None:
    st.header("💬 Ask Questions About Your Data")

    # Query input
    user_query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What are the top 5 products by sales? or Show me the correlation between age and income",
        key="query_input"
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_button = st.button("🔍 Analyze", use_container_width=True)

    # Process query
    if analyze_button and user_query:
        if st.session_state.agent is None:
            st.error(
                "Agent not initialized. Please check your .env file and reload the page.")
        else:
            with st.spinner("Analyzing your data..."):
                try:
                    # Enhance the query to ensure execution
                    enhanced_query = f"{user_query}\n\nIMPORTANT: Execute the necessary Python code and provide the actual results/output, not just code examples."
                    
                    # Get response from LangChain agent
                    response = st.session_state.agent.invoke(enhanced_query)

                    # Extract the output
                    if isinstance(response, dict) and 'output' in response:
                        answer = response['output']
                    else:
                        answer = str(response)

                    # Store in session state
                    st.session_state.current_query = user_query
                    st.session_state.current_response = answer

                    # Add to chat history
                    st.session_state.chat_history.append({
                        'query': user_query,
                        'response': answer
                    })

                except Exception as e:
                    st.error(f"Error processing query: {str(e)}")
                    answer = None

    # Display current response
    if st.session_state.current_response:
        st.markdown("### 📝 Analysis Result")
        st.markdown(f"""
            <div class="response-box">
                <strong>Question:</strong> {html.escape(st.session_state.current_query)}
            </div>
        """, unsafe_allow_html=True)
        st.markdown("**Answer:**")
        st.markdown(st.session_state.current_response)

        # Visualization generation button
        st.markdown("---")
        st.markdown("### 📊 Generate Visualizations")
        st.info("Click below to generate context-aware charts and infographics based on your question and analysis")

        if st.button("✨ Generate Charts & Infographics", use_container_width=True):
            if st.session_state.lida_manager is None:
                st.error(
                    "LIDA manager not initialized. Please check your configuration.")
            else:
                with st.spinner("Generating visualizations... This may take a moment."):
                    charts, infographics = generate_visualizations(
                        st.session_state.lida_manager,
                        st.session_state.textgen_config,
                        st.session_state.df,
                        st.session_state.current_query,
                        st.session_state.current_response
                    )

                    if charts:
                        st.markdown("### 📈 Recommended Charts")

                        # Display charts in columns
                        if len(charts) >= 2:
                            col1, col2 = st.columns(2)
                            columns = [col1, col2]
                        else:
                            columns = [st.container()]

                        for idx, chart in enumerate(charts[:2]):
                            with columns[idx % 2]:
                                st.markdown(f"""
                                    <div class="chart-container">
                                        <h4>{chart['goal']}</h4>
                                    </div>
                                """, unsafe_allow_html=True)

                                if chart['raster']:
                                    display_image_from_base64(chart['raster'])

                                with st.expander("View Code"):
                                    st.code(chart['code'], language='python')

                    if infographics:
                        st.markdown("---")
                        st.markdown("### 🎨 Professional Infographics")

                        # Display infographics
                        if len(infographics) >= 2:
                            col1, col2 = st.columns(2)
                            columns = [col1, col2]
                        else:
                            columns = [st.container()]

                        for idx, infographic in enumerate(infographics[:2]):
                            with columns[idx % 2]:
                                st.markdown(f"""
                                    <div class="chart-container">
                                        <h4>{infographic['goal']}</h4>
                                    </div>
                                """, unsafe_allow_html=True)

                                if hasattr(infographic['image'], 'raster') and infographic['image'].raster:
                                    display_image_from_base64(
                                        infographic['image'].raster)

                    if not charts and not infographics:
                        st.warning(
                            "No visualizations could be generated. This might happen if the query doesn't lend itself well to visualization.")

    # Display chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 📜 Conversation History")
        with st.expander("View Previous Questions", expanded=False):
            for idx, item in enumerate(reversed(st.session_state.chat_history[:-1] if st.session_state.current_response else st.session_state.chat_history)):
                st.markdown(
                    f"**Q{len(st.session_state.chat_history)-idx}:** {item['query']}")
                st.markdown(item['response'])
                st.markdown("---")

else:
    # Welcome screen
    st.info("👈 Please upload a CSV file from the sidebar to get started!")

    st.markdown("""
    ### 🎯 What can you do with this app?
    
    1. **Upload CSV Data** - Load your dataset through the sidebar
    2. **Ask Natural Questions** - Query your data using plain English
    3. **Get AI-Powered Answers** - Receive intelligent analysis from GPT-4o
    4. **Generate Visualizations** - Create context-aware charts and professional infographics
    
    ### 💡 Example Questions:
    - "What are the top 5 categories by revenue?"
    - "Show me the distribution of ages in the dataset"
    - "What is the correlation between price and sales?"
    - "Analyze trends over time"
    - "Compare performance across different regions"
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Powered by LangChain, LIDA & GPT-4o | Built with ❤️ using Streamlit</p>
    </div>
""", unsafe_allow_html=True)
