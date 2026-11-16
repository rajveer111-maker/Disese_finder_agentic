# ANDI demo for a Hugging Face Docker Space: one container serves the FastAPI backend and the statically
# exported dashboard on port 7860. Copy this file and README.md (from this folder) to the root of the Space.

# 1) build the dashboard as static files (API on the same origin)
FROM node:22-slim AS dashboard
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ENV NEXT_STATIC_EXPORT=1 NEXT_PUBLIC_API_URL=""
RUN npm run build

# 2) backend with the released specialists and the trained arbiter (CPU only)
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY deploy/huggingface_space/requirements.txt ./requirements-space.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-space.txt
COPY --chown=user api.py config.py ./
COPY --chown=user models/ ./models/
COPY --chown=user utils/ ./utils/
COPY --chown=user example_cases/ ./example_cases/
COPY --from=dashboard --chown=user /web/out ./frontend/out
USER user
ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "api.py"]
