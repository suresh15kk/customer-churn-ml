# Base image — Python 3.12 slim version
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Copy requirements first (faster builds)
COPY requirements.txt .

# Install all libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy everything else into container
COPY . .

# Expose port 8000
EXPOSE 8000

# Start the API when container runs
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
