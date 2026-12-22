# use an official python base image
FROM python:3.11-slim

# set the working directory inside the contianer
WORKDIR /app

# Prevent Python from generating cache files
ENV PYTHONDONTWRITEBYTECODE=1

# Ensure Python output appears immediately
ENV PYTHONUNBUFFERED=1

# copy dependency list first
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# copy application files
COPY . .

# Expose streamlit's default port
EXPOSE 8501

# Start the Streamlit application
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
