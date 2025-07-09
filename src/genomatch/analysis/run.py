import os
import pandas as pd

import genomatch.analysis.calibration as calib
import genomatch.analysis.stats as stats
import genomatch.analysis.sensitivity as sensit


def run_pipeline(
    batch_dir: str,
    donor_name: str,
    donor_id: int,
    exp_df: pd.DataFrame,
    force: bool = False,
):
    """
    Orchestrate the full pipeline: calibration -> stats extraction -> sensitivity analysis
    """
    # 1. Calibration
    print("\n[STEP 1] Running calibration...")
    calib.main(
        batch_dir=batch_dir,
        donor_id=donor_id,
        donor_name=donor_name,
        exp_df=exp_df,
        force=force,
        plot=True
    )

    # 2. Stats Extraction
    print("\n[STEP 2] Extracting simulation stats...")
    stats.main(
        batch_dir=batch_dir,
        force=force,
        calibration_file=os.path.join(
            batch_dir, "dlc_calibration", f"dlc_calibration_{donor_name}_z_scores.tsv"
        )
    )

    # 3. Sensitivity (ANOVA/Sobol)
    print("\n[STEP 3] Running sensitivity analysis (ANOVA, Sobol)...")
    stats_dir = os.path.join(batch_dir, "stats_analysis")
    dloop_specs_path = os.path.join(stats_dir, "dloop_specs.tsv")
    df_dloops = pd.read_csv(dloop_specs_path, sep="\t", index_col=0)

    # Adapter ici la récupération des params et métriques selon ton pipeline
    params = [col for col in df_dloops.columns if col.startswith("k") or col.startswith("kon") or col.startswith("koff")]
    metrics = [c for c in df_dloops.columns if c not in params]

    df_sensitivity = sensit.main(
        df_dloops,
        param_cols=params,
        metric_cols=metrics,
        max_interaction_order=2
    )
    out_path = os.path.join(stats_dir, "dloops_specs_params_variance.tsv")
    df_sensitivity.to_csv(out_path, sep='\t', index=False)
    print(f"[DONE] Sensitivity table saved to {out_path}")

if __name__ == "__main__":
    # Exemple pour WT DLC
    root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-07-08-13-55-59"
    donor_name = "lys2"
    donor_id = 0

    # experimental point from WT DLC
    df_exp_dlc_1 = pd.DataFrame({
        "time_hour": [1, 2, 4, 6, 8],
        "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_exp_dlc_2 = pd.DataFrame({
        "time_hour": [2, 3, 4, 6],
        "time_frac": [0.25, 0.375, 0.5, 0.75],
        "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
    })


    run_pipeline(
        batch_dir=root_dir,
        donor_name=donor_name,
        donor_id=donor_id,
        exp_df=df_exp_dlc_1,
        force=False,
    )
