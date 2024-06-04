BootStrap: docker
From: ubuntu:22.04

%labels
    AUTHOR  Nicolas Mendiboure
    VERSION 1.0


%environment
    export PATH=$PATH:/opt/conda/bin/
    . /opt/conda/bin/activate /opt/genomatch_env

%files
    LICENSE /opt/genomatch/LICENSE
    README.md /opt/genomatch/README.md
    environment.yml /opt/genomatch/environment.yml
    requirements.txt /opt/genomatch/requirements.txt
    setup.py /opt/genomatch/setup.py
    slurm /opt/genomatch/slurm
    src /opt/genomatch/src
    test_data /opt/genomatch/test_data
    tests /opt/genomatch/tests
    yaml /opt/genomatch/yaml
    img /opt/genomatch/img


%post
    apt update && apt upgrade -y
    apt install -y build-essential wget git curl python3
    apt clean -y


    curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    sh ./Miniconda3-latest-Linux-x86_64.sh -p /opt/conda -b

    /opt/conda/bin/conda config --add channels defaults
    /opt/conda/bin/conda config --add channels conda-forge
    /opt/conda/bin/conda config --add channels bioconda
    /opt/conda/bin/conda install -y -c conda-forge mamba
    
    /opt/conda/bin/mamba env create -p /opt/genomatch_env -f /opt/genomatch/environment.yml
    . /opt/conda/bin/activate /opt/genomatch_env
    
    /opt/conda/bin/mamba clean --all -y
    /opt/genomatch_env/bin/pip install -e /opt/genomatch


%runscript
    . /opt/conda/bin/activate /opt/genomatch_env
    exec "$@"

