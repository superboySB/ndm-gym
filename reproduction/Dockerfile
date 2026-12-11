# Quadrotor reproduction only; no Isaac Lab or external project is needed.
# This public base is Python 3.12.16, also used by the recorded experiments.
ARG BASE_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg MUJOCO_GL=egl \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install --no-install-recommends -y git build-essential libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/ndm-official
ENV PATH="/opt/ndm-official/bin:${PATH}"
COPY reproduction/requirements.txt /tmp/ndm-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/ndm-requirements.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/ndm-official/packages.txt
COPY reproduction/requirements-plots.txt /tmp/ndm-plots-requirements.txt
RUN cp /opt/ndm-official/packages.txt /opt/ndm-official/training-packages.txt \
    && python -m pip install --no-cache-dir -r /tmp/ndm-plots-requirements.txt \
    && python -m pip check \
    && python -m pip freeze > /opt/ndm-official/packages.txt
COPY reproduction/entrypoint.sh /usr/local/bin/ndm-reproduction
RUN chmod +x /usr/local/bin/ndm-reproduction
WORKDIR /workspace/ndm-gym
ENTRYPOINT ["/usr/local/bin/ndm-reproduction"]
CMD ["python", "--version"]
