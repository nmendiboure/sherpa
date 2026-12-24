# The paths of this machine, read by every script of bash/. Copy it once and edit the copy:
#   cp bash/site.example.sh bash/site.sh
# bash/site.sh is ignored by git: logins and paths stay on the machine. Every line is optional.

# The Slurm script of the cluster, which holds the resources of one node (cores, memory, time):
#   in2p3/run_htc.sh   CC-IN2P3, one Slurm job per shard (the default)
#   in2p3/run_hpc.sh   CC-IN2P3, one Slurm job of N nodes
#   ifb/run.sh         IFB
#   psmn/run.sh        PSMN
CLUSTER=in2p3/run_htc.sh

# Outputs: large storage on a cluster (default: outputs/ in the clone).
# OUTDIR=/<large storage>/sherpa-outputs

# Slurm account, when the cluster asks for one (IFB: the project name).
# export SBATCH_ACCOUNT=<project>
