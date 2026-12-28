FROM python:3.10.19-slim
WORKDIR /model
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
ENTRYPOINT ["sh","run.sh"]
