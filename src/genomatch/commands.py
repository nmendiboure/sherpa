import os
from docopt import docopt


import genomatch.kmerization as km
import genomatch.common.log as log
import genomatch.classes.batch as ba

logger = log.logger


def check_exists(*args):
    """Check if a file exists."""
    for file_path in args:
        if os.path.exists(file_path):
            return
        else:
            logger.error(f"File {file_path} does not exist.")
            raise FileNotFoundError(f"File {file_path} does not exist.")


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
        kmerization -f FILAMENT -g GENOME -s SSHIC -p PROBES... [-k KSIZE] [-b BINSIZE] [-F] [-o OUTPUT] [-t THREADS]

    Arguments:
        -f FILAMENT, --filament FILAMENT        Path to the filament file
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
        check_exists(
            self.args["--filament"],
            self.args["--genome"],
            self.args["--sshic-path"]
        )

        km.kmerize(
            filament_path=self.args["--filament"],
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
        run -i INPUT

    Arguments:
        -i INPUT, --input INPUT     Path to YAML configuration input file
    """

    def execute(self):
        check_exists(
            self.args["--input"]
        )

        confyaml = self.args["--input"]
        batch = ba.Batch(confyaml)
        batch.run()



