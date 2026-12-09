FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY . .
RUN bash system/build_cpu.sh
CMD ["python3", "python/01_basics.py"]
