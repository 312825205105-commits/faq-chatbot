# CampusMate – Smart FAQ Assistant

CampusMate is a beginner-friendly college FAQ chatbot built with Flask, NLTK, and scikit-learn. It compares a student's question with FAQ questions and their alternative phrasings using TF-IDF and cosine similarity. FAQs are stored in `faq_data.json`, so they can be edited without changing the matching code.

## Requirements

- Python 3.9 or newer
- VS Code with the Python extension

## Run in VS Code

1. Open the `CampusMate` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt instead:
   ```bat
   .venv\Scripts\activate.bat
   ```

4. Install the project dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Start the Flask application:
   ```powershell
   python app.py
   ```

6. Open **http://127.0.0.1:5000** in your browser. Stop the server with `Ctrl+C`.

## How question matching works

1. NLTK's `RegexpTokenizer` splits text into words. The preprocessing function lowercases text, removes punctuation, and filters common filler words. It uses no downloaded NLTK data files.
2. `TfidfVectorizer` turns every FAQ question and alternative phrasing into a numerical vector.
3. Cosine similarity compares the submitted question with those vectors.
4. The chatbot returns the answer for the closest FAQ if its score meets the threshold in `app.py`. Otherwise it politely asks the student to try a college-services question.

The included dataset has 28 FAQs. Edit or add entries in `faq_data.json`; each entry needs a `question`, an `answer`, and an `alternatives` list.
