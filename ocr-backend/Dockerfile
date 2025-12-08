# Use Python 3.9
FROM python:3.9

# Set working directory
WORKDIR /code

# Copy requirements and install
COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy the rest of the application
COPY . .

# Create the test folder if missing (fixes your QuickLoad bug)
RUN mkdir -p /code/test

# Give permission to write to that folder (important for Hugging Face)
RUN chmod -R 777 /code/test

# Open Port 7860 (Hugging Face default)
CMD ["python", "app.py"]