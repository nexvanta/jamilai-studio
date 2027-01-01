FROM python:3.10-slim

# কাজের ফোল্ডার সেট করা
WORKDIR /app

# প্রয়োজনীয় সিস্টেম প্যাকেজ ইনস্টল (ফন্ট ও ইমেজ সাপোর্টের জন্য)
RUN apt-get update && apt-get install -y \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# প্যাকেজগুলো ইনস্টল করা
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# সব প্রজেক্ট ফাইল কপি করা
COPY . .

# জেনারেটেড লোগোর ফোল্ডার ও পারমিশন নিশ্চিত করা
RUN mkdir -p generated_logos chroma_db && chmod -R 777 generated_logos chroma_db

# Hugging Face-এর ডিফল্ট পোর্ট 7860
EXPOSE 7860

# সার্ভার রান করা
CMD ["uvicorn", "class04_api_server:app", "--host", "0.0.0.0", "--port", "7860"]