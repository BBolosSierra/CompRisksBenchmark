


## Docker

To ensure computational reproducibility, this project provides Docker images for both the R and Python environments. The images are built from the Dockerfiles located in the `docker/` directory and recreate the exact software environments used during development. For the R environment, package versions are restored from the `R/renv.lock` file.

Build the R image:

```bash
docker build -f docker/r-Dockerfile -t benchmark-r .
```

Run the R container:

```bash
docker run --rm -it benchmark-r
```

Similarly, build the Python image:

```bash
docker build -f docker/py-Dockerfile -t benchmark-python .
```

Run the Python container:

```bash
docker run --rm -it benchmark-python
```
Build the Python image:

```bash
docker build --platform linux/amd64 -f docker/py-Dockerfile -t benchmark-python .
```
Run the Python container:

```bash
docker run --rm -it --platform linux/amd64 benchmark-python
```

