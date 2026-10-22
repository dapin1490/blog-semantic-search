FROM python:3.12-slim

# 저장소가 볼륨으로 붙으므로 바이트코드 파일을 만들지 않는다
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENTRYPOINT ["python", "-m", "blogsearch"]
