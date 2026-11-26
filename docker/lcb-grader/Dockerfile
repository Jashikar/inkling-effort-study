# Sandbox for grading model-written code with LiveCodeBench's official grader.
# Runtime isolation (no network, memory/CPU/pid limits, read-only fs, no caps,
# non-root user) is applied by `docker run` flags in scoring/livecodebench.py.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir numpy==2.2.6
WORKDIR /grader
COPY testing_util.py grade.py ./
USER 65534:65534
ENTRYPOINT ["python", "/grader/grade.py"]
