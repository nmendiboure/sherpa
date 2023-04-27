import postprocess.trajectories as traj
import postprocess.barplot as barp
import postprocess.heatmap as heat


if __name__ == "__main__":

    traj.plot_timeseries_trajectories(
        timeseries_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/timeseries",
        plots_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        lengths=["LY", "L", "L500"],
        how_many=2
    )

    traj.plot_population_timeseries(
        input_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        output_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        lengths=["LY", "L", "L500"]
    )

    heat.contacts_heatmap(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        contact_type="filament"
    )

    heat.contacts_heatmap(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        contact_type="dloop"
    )

    barp.dloop_bins_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        plot_type="count"
    )

    barp.dloop_bins_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
        plot_type="avg_size"
    )
