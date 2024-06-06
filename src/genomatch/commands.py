import os
from docopt import docopt


import genomatch.kmerization as km
import genomatch.common.log as log
import genomatch.classes.batch as ba

logger = log.logger



class AbstractCommand:
    """Base class for the commands"""

    def __init__(self, command_args, global_args):
        """
        Initialize the commands.

        :param command_args: arguments of the command
        :param global_args: arguments of the program
        """
        self.args = docopt(self.__doc__, argv=command_args)
        self.global_args = global_args

    def execute(self):
        """Execute the commands"""
        raise NotImplementedError


class Kmerize(AbstractCommand):
    """
    Create an Index for each possible k-mer.
    Example 8-mer : 4**8 = 65536 possible sequences.
    For each of them, we reference where they appear in the genome,
    on both forward and reverse strands.
    We record the positions, the number of occurrences and rebin the postions
    in a fixed size bin.

    Usage:
        kmerize -g GENOME -s SSHIC -p PROBES... [-k KSIZE] [-b BINSIZE] [-F] [-o OUTPUT] [-t THREADS]

    Arguments:
        -g GENOME, --genome GENOME              Path to the genome file
        -k KSIZE, --ksize KSIZE                 Size of the k-mer [default: 8]
        -p PROBES, --probes PROBES              List of probes to keep for hic contacts
                                                (e.g., keep only the 4 best probes on left DSB side etc ..)
        -s SSHIC, --sshic-path SSHIC            Path to the Hi-C file containing
                                                contacts between filament and genome



    Options:
        -b BINSIZE, --binsize BINSIZE           Size of the bins [default: 20000]
        -F, --force                             Force the overwrite of the output file
                                                [default: False]
        -o OUTPUT, --output OUTPUT              Path to the output file
        -t THREADS, --threads THREADS           Number of threads to use [default: 1]
    """

    def execute(self):
        km.kmerize(
            genome_path=self.args["--genome"],
            sshic_path=self.args["--sshic-path"],
            probes=self.args["--probes"],
            ksize=int(self.args["--ksize"]),
            bin_size=int(self.args["--binsize"]),
            force=self.args["--force"],
            output_dir=self.args["--output"],
            threads=int(self.args["--threads"]),
        )


class Run(AbstractCommand):
    """
    Run the main homology search process simulation using the k-mers index generated.

    Usage:
        run -c CONFIG [-g GENOME] [-k KMERUS] [-o OUTPUT] [-t THREADS]

    Arguments:

        -c CONFIG, --config CONFIG              Path to YAML configuration input file.

        -g GENOME, --genome GENOME              Path to the genome file [default: None]

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file [default: None]

        -o OUTPUT, --output OUTPUT              Path to the output directory [default: None]

    Options:

        -t THREADS, --threads THREADS           Number of threads to use [default: 1]

    """

    def execute(self):
        confyaml = self.args["--config"]
        n_cpus = int(self.args["--threads"])
        batch = ba.Batch(
            config_path=confyaml,
            genome_path=self.args["--genome"],
            kmerus_path=self.args["--kmerus"],
            outdir_path=self.args["--output"],
            n_cpus=n_cpus
        )
        batch.run()



