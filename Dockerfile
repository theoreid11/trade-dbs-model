FROM us-central1-docker.pkg.dev/webb-store/images/infrastructure/docker-python3.10:20230514

# Set the working directory in the container
WORKDIR /code

# Copy the current directory contents into the container at /app
COPY ./requirements.txt /code/requirements.txt

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt


# Define environment variable
#ENV PYTHONPATH "${PYTHONPATH}:/code/app/data"
COPY ./app/ /code/app/

# Run app.py when the container launches
CMD ["fastapi","run","app/main.py","--port","80"]