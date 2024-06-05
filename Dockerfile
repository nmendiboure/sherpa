FROM ubuntu:22.04

LABEL author="Nicolas Mendiboure"
LABEL version="1.0"

ENV PATH $PATH:/opt/conda/bin

COPY README.md /opt/genomatch/README.md
COPY environment.yml /opt/genomatch/environment.yml
COPY requirements.txt /opt/genomatch/requirements.txt
COPY setup.py /opt/genomatch/setup.py
COPY slurm /opt/genomatch/slurm
COPY src /opt/genomatch/src
COPY yaml /opt/genomatch/yaml
COPY test_data /opt/genomatch/test_data

RUN apt update && apt upgrade -y
RUN apt install -y build-essential wget git curl python3
RUN apt clean -y
RUN curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
RUN sh ./Miniconda3-latest-Linux-x86_64.sh -p /opt/conda -b
RUN /opt/conda/bin/conda config --add channels defaults
RUN /opt/conda/bin/conda config --add channels conda-forge
RUN /opt/conda/bin/conda config --add channels bioconda
RUN /opt/conda/bin/conda install -y -c conda-forge mamba
RUN /opt/conda/bin/mamba env create -p /opt/genomatch_env -f /opt/genomatch/environment.yml

RUN . /opt/conda/bin/activate /opt/genomatch_env
RUN /opt/conda/bin/conda clean --all -y
RUN /opt/genomatch_env/bin/pip install -e /opt/genomatch

RUN mkdir -p /opt/genomatch/data
RUN mkdir -p /opt/genomatch/data/inputs
RUN mkdir -p /opt/genomatch/data/outputs

WORKDIR /opt/genomatch

ENTRYPOINT ["/bin/bash", "-c", "source /opt/conda/bin/activate /opt/genomatch_env && exec bash"]
CMD ["bash"]