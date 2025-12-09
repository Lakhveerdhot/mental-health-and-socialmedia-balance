# Mental Health & Social Media App

A Streamlit application to analyze the relationship between social media usage and mental health.

## Setup Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/Lakhveerdhot/mental-health-and-socialmedia-balance.git
   cd mental-health-and-socialmedia-balance
   ```

2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.streamlit` folder and add your `secrets.toml` file inside it with your API keys:
   ```bash
   mkdir .streamlit
   # Add your API keys to .streamlit/secrets.toml
   ```

4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Project Structure
- `app.py` - Main application file
- `requirements.txt` - Python dependencies
- `.gitignore` - Git ignore file

## Note
- Make sure to add your API keys in `.streamlit/secrets.toml`
- The `.streamlit` folder is in `.gitignore` to protect your API keys
