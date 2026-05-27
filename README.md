# 💬 Sentiment Analysis NLP Dashboard

A powerful, interactive **Sentiment Analysis Dashboard** built with Streamlit and FastText that enables real-time sentiment classification for individual texts and bulk CSV files.

## ✨ Features

- 🔍 **Single Text Analysis** - Analyze any piece of text and get instant sentiment predictions with confidence scores
- 📂 **Bulk CSV Processing** - Upload CSV files and analyze thousands of rows at once
- 📊 **Sentiment Distribution Charts** - Visualize sentiment breakdown with pie charts
- ☁️ **Word Cloud Generation** - Automatically generate word clouds from analyzed text
- 💾 **Downloadable Results** - Export analysis results as CSV for further processing
- 🎯 **Multi-class Classification** - Classifies text as Positive, Negative, or General
- ⚡ **Fast Inference** - Powered by lightweight FastText model for quick predictions

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/umarfarooq003/Sentiment-Analysis-NLP-Dashboard.git
   cd Sentiment-Analysis-NLP-Dashboard
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the FastText model**
   - Place your `fasttext_improved_final_1.bin` file in the project root directory
   - The model file should be in the same directory as `app.py`

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

   The dashboard will open in your browser at `http://localhost:8501`

## 📦 Dependencies

- **streamlit** - Web framework for data applications
- **pandas** - Data manipulation and CSV handling
- **matplotlib** - Visualization and charting
- **fasttext-wheel** - Fast text classification model
- **wordcloud** - Word cloud generation

See `requirements.txt` for specific versions.

## 📖 Usage

### Single Text Analysis

1. Navigate to the **🔍 Single Text Analysis** tab
2. Enter your text in the text area
3. Click **Analyze Sentiment** button
4. View the sentiment prediction with:
   - Predicted sentiment label (Positive/Negative/General)
   - Confidence percentage
   - Score breakdown across all classes

### Bulk CSV Analysis

1. Navigate to the **📂 Bulk CSV Analysis** tab
2. Upload a CSV file using the file uploader
3. Select which column contains the text to analyze
4. Click **Analyze All Rows**
5. View results including:
   - Summary metrics (total rows, positive/negative/general counts)
   - Results table with original data + sentiment predictions
   - Sentiment distribution pie chart
   - Word cloud visualization
6. Download results as CSV using the **⬇️ Download results as CSV** button

## 🏗️ Project Structure

```
Sentiment-Analysis-NLP-Dashboard/
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── fasttext_improved_final_1.bin      # FastText model (not included)
└── README.md                          # This file
```

## 🎨 Sentiment Categories

The dashboard classifies text into three categories:

| Sentiment | Emoji | Color | Meaning |
|-----------|-------|-------|---------|
| **Positive** | 😊 | Green (#16a34a) | Positive/favorable sentiment |
| **Negative** | 😞 | Red (#dc2626) | Negative/unfavorable sentiment |
| **General** | 😐 | Amber (#d97706) | Neutral or general sentiment |

## 🔧 Configuration

Edit the following in `app.py` to customize:

```python
MODEL_PATH = "fasttext_improved_final_1.bin"  # Path to your model file

LABEL_MAP = {
    "__label__positive": "Positive",
    "__label__negative": "Negative",
    "__label__general":  "General",
}

COLOR_MAP = {
    "Positive": "#16a34a",   # green
    "Negative": "#dc2626",   # red
    "General":  "#d97706",   # amber
}

EMOJI_MAP = {
    "Positive": "😊",
    "Negative": "😞",
    "General":  "😐",
}
```

## 💡 How It Works

1. **Model Loading** - FastText model is loaded once and cached for performance
2. **Text Cleaning** - Input text is preprocessed (removing newlines, extra spaces)
3. **Prediction** - FastText model predicts sentiment and confidence score
4. **Visualization** - Results are displayed with charts and metrics

## 📊 Supported File Formats

- **CSV files** (.csv)
- UTF-8 and Latin-1 encodings supported

## ⚙️ Advanced Features

### Text Cleaning
- Automatically removes newlines and extra whitespace
- Normalizes text for consistent predictions

### Error Handling
- Graceful handling of encoding issues (UTF-8 and Latin-1)
- Empty file detection
- Missing model file detection

### Performance Optimization
- Model caching with `@st.cache_resource`
- Progress tracking for bulk analysis
- Efficient batch processing

## 🐛 Troubleshooting

### Model File Not Found
**Error:** `❌ Model file **fasttext_improved_final_1.bin** not found.`

**Solution:** Ensure the FastText model file is placed in the same directory as `app.py`

### Encoding Issues
The app automatically handles common encoding issues when reading CSV files.

### Slow Performance
- The first run loads the model, which may take a moment
- Subsequent analyses are fast thanks to caching
- Large CSV files are processed with progress tracking

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 📝 License

This project is open-source. Feel free to use it for personal or commercial projects.

## 🙏 Acknowledgments

- **Streamlit** - For the amazing web framework
- **FastText** - For fast and efficient text classification
- **scikit-learn ecosystem** - For supporting libraries

## 📧 Contact

For questions or feedback, feel free to reach out!

---

**Built with ❤️ using Streamlit, FastText, and Python**
