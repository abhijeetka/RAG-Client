# Use an official Python runtime as a parent image
FROM python:3.13-slim

# Set the working directory
WORKDIR /app

# Copy requirements (if exists) and install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY main.py .env .
COPY src/ /app/src/

# Expose the port the MCP server runs on
EXPOSE 8000

# Set environment variables (optional, can be overridden)
# ENV HOST=https://lazsa-dis.calibo.com

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"] 