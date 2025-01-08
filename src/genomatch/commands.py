from docopt import docopt

import genomatch.kmerization as km
import genomatch.classes.batch as ba
import genomatch.aggregate as ag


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

class Aggregate(AbstractCommand):
    """
    TODO : description of aggregate command

    Usage:
        aggregate -b BATCH -s SIMUS_DIR... [-c CONVOLUTIONS...] [-L] [-f FORMAT] [-p PLOTS...]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR                     Path to the batch directory

        -s SIMUS_DIR, --simus SIMUS_DIR                     Path to the simu(s) directory

    Options:

        -c CONVOLUTIONS, --convolutions CONVOLUTIONS        Convolution sizes for DLC aggregated plots
                                                            [default: None]

        -L, --log                                           Log scale for the heatmap plots [default: True]

        -f FORMAT, --format FORMAT                          Format of the plots [default: png]

        -p PLOTS, --plots PLOTS                              List of plots to generate
                                                            [default: dlc_aggregated, bins_contacts_aggregated,
                                                            bins_contacts_dloops_aggregated]
    """

    def execute(self):
        if self.args["--batch"] is None:
            raise ValueError("Batch directory is required for aggregation.")

        if self.args["--simus"] is None:
            raise ValueError("Simulations directory is required for aggregation.")
        else:
            if len(self.args["--simus"]) == 1:
                self.args["--simus"] = self.args["--simus"][0]

        if self.args["--convolutions"] is not None:
            convolutions = [int(c) for c in self.args["--convolutions"]]
        else:
            convolutions = None

        if self.args["--plots"] is not None:
            plots = self.args["--plots"]
        else:
            plots = ["dlc_aggregated", "bins_contacts_aggregated", "bins_contacts_dloops_aggregated"]

        ag.main(
            batch_dir=self.args["--batch"],
            simulations=self.args["--simus"],
            filaments="all",
            format_=self.args["--format"],
            convolutions=convolutions,
            log=self.args["--log"],
            plots=plots
        )

class Compress(AbstractCommand):
    # TODO : description of compress command
    pass


class Kmerize(AbstractCommand):
    """
    Create an Index for each possible k-mer.
    Example 8-mer : 4**8 = 65536 possible sequences.
    For each of them, we reference where they appear in the genome,
    on both forward and reverse strands.
    We record the positions, the number of occurrences and rebin the postions
    in a fixed size bin.

    Usage:
        kmerize -b BINNING -s SPARSE -g GENOME -f FRAGS -k KSIZE -o OUTPUT [-F]  [-P]

    Arguments:
        -b BINNING, --binning BINNING               Rebin the Hi-C sparse matrix.
                                                    Need to specify a unit among those bp|kb|Mb
                                                    [default: 20kb]

        -f FRAGS, --frags FRAGS                     Path to the fragments file (frags.txt) rebinned
                                                    Generated with the hicstuff rebin command

        -g GENOME, --genome GENOME                  Path to the genome file

        -k KSIZE, --ksize KSIZE                     Size of the k-mer [default: 8]

        -o OUTPUT, --output OUTPUT                  Path to the output file

        -s SPARSE, --sparse SPARSE                  Path to the sparse binned matrix file (hicstuff graal output, .txt)
                                                    Generated with the hicstuff rebin command

    Options:
        -F, --force                                 Force the overwrite of the output file [default: False]

        -P, --plot                                  Plot the distribution of the k-mers [default: False]


    """

    def execute(self):
        km.kmerize(
            genome_path=self.args["--genome"],
            sparse_binned_path=self.args["--sparse"],
            fragments_binned_path=self.args["--frags"],
            ksize=int(self.args["--ksize"]),
            force=self.args["--force"],
            binning=self.args["--binning"],
            plot=self.args["--plot"],
            output_dir=self.args["--output"],
        )


class Run(AbstractCommand):
    """
    Run the main homology search process simulation using the k-mers index generated.

    Usage:
        run -c CONFIG [-g GENOME] [-k KMERUS] [-o OUTPUT]

    Arguments:

        -c CONFIG, --config CONFIG              Path to YAML configuration input file.

        -g GENOME, --genome GENOME              Path to the genome file [default: None]

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file [default: None]

        -o OUTDIR, --outdir OUTDIR              Path to the output directory [default: None]
    """

    def execute(self):
        confyaml = self.args["--config"]
        batch = ba.Batch(
            config_path=confyaml,
            genome_path=self.args["--genome"],
            kmerus_path=self.args["--kmerus"],
            outdir_path=self.args["--outdir"]
        )
        batch.run()



