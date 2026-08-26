FROM python:3.9-slim

WORKDIR /NLP_project

# 1. Copy the requirements
COPY requirements.txt .

# 2. Install AND download NLTK in one single layer
# We use -U to force an update/check of the packages
RUN pip install --no-cache-dir -r requirements.txt && \
    python -m nltk.downloader stopwords

# 3. Copy the rest
COPY . .

CMD ["python", "src/train.py"]