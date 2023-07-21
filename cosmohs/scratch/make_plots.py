import postprocess.trajectories as traj
import postprocess.barplot as bar
import postprocess.heatmap as heat
import postprocess.footprint as fp


if __name__ == "__main__":

    fp.filament_view(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/footprints",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots"
    )

    traj.plot_timeseries(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/timeseries",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        plot_type="trajectories"
    )

    traj.plot_timeseries(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/timeseries",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots/trajectories",
        plot_type="population"
    )

    heat.contacts_heatmap(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/bins",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots/heatmaps",
        contact_type="filament"
    )

    heat.contacts_heatmap(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/bins",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots/heatmaps",
        contact_type="dloop"
    )

    bar.dloop_bins_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        plot_type="count"
    )

    bar.dloop_bins_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        plot_type="avg_size"
    )
