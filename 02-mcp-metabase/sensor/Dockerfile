FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sensor.py .

# ENTRYPOINT is fixed: this image is always "the sensor program".
# CMD holds the DEFAULT arguments, which docker-compose overrides per machine.
# Run:  docker run <img> --machine-id CNC-07 --machine-type H --interval 1
# and those args are appended after the entrypoint, replacing the CMD below.
ENTRYPOINT ["python", "-u", "sensor.py"]
CMD ["--machine-id", "M-00", "--machine-type", "L", "--interval", "2"]
