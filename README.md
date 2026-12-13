# Tiktokenizer

A Streamlit app that counts prompt tokens and shows text → chunks → token IDs.

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and add these files, keeping `.streamlit/config.toml` in its folder.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, then choose your repository and branch.
4. Set the main file path to `app.py` and click **Deploy**.

## Notes
- Counts are for raw text. Chat APIs add a few tokens per message.
- These are OpenAI encodings. Counts for Claude, Gemini or Llama will differ.
