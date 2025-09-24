## To use it in local machine use: 
#docker pull ghcr.io/karlamonterrubiog/comprisksvignettes:latest
#docker run --rm -it \
#  -v "$PWD":/work -w /work \
#  ghcr.io/karlamonterrubiog/comprisksvignettes:latest R --version

## Here the actual Dockerfile
FROM ghcr.io/karlamonterrubiog/comprisksvignettes:latest

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgit2-dev libssl-dev libcurl4-openssl-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*


### After the building up on the docker image, then we do the following:
#docker build -t comprisksvignettes-benchmark:2025.09 .
#docker run --rm -it -v "$PWD":/work -w /work comprisksvignettes-benchmark:2025.09 R -q

