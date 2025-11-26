# AI-Powered Data Analysis & Visualization App

A Streamlit-based application that combines LangChain's CSV/Pandas DataFrame agent with Microsoft's LIDA library to provide natural language data analysis and automated visualization generation.

## 🎯 Features

- **CSV Data Upload**: Easy file upload with data preview
- **Natural Language Queries**: Ask questions about your data in plain English
- **AI-Powered Analysis**: Get intelligent responses from GPT-4o
- **Context-Aware Visualizations**: Generate 2 recommended charts based on your specific query
- **Professional Infographics**: Create stylized infographics from your data
- **Conversation History**: Track all your questions and answers

## 🏗️ Architecture

The application integrates three powerful AI components:

1. **LangChain Pandas DataFrame Agent**: Processes natural language queries and executes data analysis
2. **LIDA (Automatic Visualization Generation)**: Creates grammar-agnostic visualizations using LLMs
3. **GPT-4o**: Powers both the question-answering and visualization generation

## 📋 Prerequisites

- Python 3.9 or higher
- OpenAI API key with access to GPT-4o
- pip package manager

## 🚀 Installation

### 1. Clone or Download the Project

```bash
# If you have the files, navigate to the project directory
cd /path/to/project
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env file and add your OpenAI API key
# Replace 'your_openai_api_key_here' with your actual API key
```

Your `.env` file should look like:

```
OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxx
MODEL_NAME=gpt-4o
```

## 🎮 Usage

### 1. Run the Application

```bash
streamlit run csv_visualization_app.py
```

The app will open in your default browser at `http://localhost:8501`

### 2. Upload Your Data

- Click on "Browse files" in the sidebar
- Select a CSV file from your computer
- The app will load and display a preview of your data

### 3. Ask Questions

Enter natural language questions in the text input, such as:

- "What are the top 5 products by sales?"
- "Show me the average revenue by category"
- "What is the correlation between age and income?"
- "Analyze the distribution of customer ages"
- "Which region has the highest growth?"

### 4. Generate Visualizations

After receiving an answer:

1. Click the **"Generate Charts & Infographics"** button
2. Wait for LIDA to generate 2 context-aware charts
3. View professional infographics based on your query
4. Expand "View Code" to see the Python code behind each chart

## 📊 Example Queries by Data Type

### Sales Data

- "What are the monthly sales trends?"
- "Which products generate the most revenue?"
- "Show me sales by region"

### Customer Data

- "What is the age distribution of customers?"
- "Analyze customer segmentation"
- "Show correlations between customer attributes"

### Financial Data

- "Calculate year-over-year growth"
- "What are the profit margins by category?"
- "Show expense breakdown"

### Time Series Data

- "Display trends over time"
- "What are the seasonal patterns?"
- "Forecast next quarter's performance"

## 🔧 Configuration

### Model Selection

You can change the model in the `.env` file:

```
MODEL_NAME=gpt-4o              # Default, most capable
MODEL_NAME=gpt-4-turbo         # Alternative, faster
MODEL_NAME=gpt-3.5-turbo       # Budget option
```

### LIDA Configuration

The app uses LIDA with the following defaults:

- **Library**: Matplotlib (for reliable chart generation)
- **Temperature**: 0.2 (for consistent results)
- **Style**: Professional business theme
- **Chart Count**: 2 recommended visualizations

You can modify these in the `initialize_lida()` and `generate_visualizations()` functions.

## 📁 Project Structure

```
project/
├── csv_visualization_app.py    # Main Streamlit application
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variable template
├── .env                       # Your actual configuration (create this)
└── README.md                  # This file
```

## 🛠️ Troubleshooting

### Issue: "OPENAI_API_KEY not found"

**Solution**: Make sure you've created a `.env` file with your API key

### Issue: Visualizations not generating

**Solution**:

- Check that your query is data-related
- Ensure the dataset has analyzable columns
- Try more specific questions

### Issue: "Module not found" errors

**Solution**:

```bash
pip install --upgrade -r requirements.txt
```

### Issue: Agent errors with certain queries

**Solution**:

- Rephrase your question more specifically
- Check that column names match your query
- Ensure data types are compatible with your question

## 🔐 Security Notes

- Never commit your `.env` file to version control
- Keep your OpenAI API key confidential
- The app allows dangerous code execution for pandas operations (required for LangChain agent)
- Only use with trusted data sources

## 📝 API Usage and Costs

This application makes calls to the OpenAI API:

- Each question costs approximately $0.01-0.05 (depending on data size)
- Visualization generation adds approximately $0.02-0.10 per generation
- Monitor your usage at https://platform.openai.com/usage

## 🎨 Customization

### Styling

Modify the CSS in the `st.markdown()` section to change colors, fonts, and layout.

### Visualization Libraries

Change the `library` parameter in `generate_visualizations()` to use:

- `"matplotlib"` (default)
- `"seaborn"`
- `"plotly"`
- `"altair"`

### Number of Charts

Modify `n=2` in the `lida.goals()` call to generate more or fewer charts.

## 🤝 Contributing

This is a demonstration application built for enterprise training purposes. For production use:

1. Add user authentication
2. Implement rate limiting
3. Add data validation
4. Include error logging
5. Add unit tests

## 📚 References

- [LangChain Documentation](https://python.langchain.com/)
- [LIDA GitHub Repository](https://github.com/microsoft/lida)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [OpenAI API Documentation](https://platform.openai.com/docs/)

## 📄 License

This project is created for educational and demonstration purposes.

## 👨‍💻 Developer

Built by REDIVAC Technologies for AI training and consulting demonstrations.

---

**Need Help?** Check the troubleshooting section or review the inline code comments for detailed explanations.
