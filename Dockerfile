## To use it in local machine use: 
# 1) Login in docker in the terminal (might need to create a tocken in github to authenticate)
# echo "<the tocken>" | docker login ghcr.io -u <github user> --password-stdin
# 2) pull the image in your local machine
#docker pull ghcr.io/karlamonterrubiog/comprisksvignettes:latest
# 3) Since I do not manage to mount in on the Rstudio Desktop, let's do 
# it on the Rstudio server. Run it in terminal and follow prompt instructions:
# docker run --rm -p 8787:8787 \
#  -v "/Users/s2595589/WORK/CompRisksVignettes":/work -w /work \
#  ghcr.io/karlamonterrubiog/comprisksvignettes:latest
# 4) run the localhost with USER: rstudio /PASSWORD: <see in the instructions prompted>
# In console run:
#system("ln -s /work ~/work")

## all previously stated would change as we link it with git repo etc. 

## Here the actual Dockerfile building on 
FROM ghcr.io/karlamonterrubiog/comprisksvignettes:latest

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgit2-dev libssl-dev libcurl4-openssl-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*


RUN install2.r markdown \
  kernelshap \
  patchwork \
  shapviz

### After the building up on the docker image, then we do the following:
#docker build -t comprisksvignettes-benchmark:2025.09 .
#docker run --rm -it -v "$PWD":/work -w /work comprisksvignettes-benchmark:2025.09 R -q

