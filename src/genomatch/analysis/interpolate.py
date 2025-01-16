import numpy as np
from scipy.signal import convolve
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Define fitting functions
def func_2nd_degree(x, *params):
    return params[0] + params[1] * x + params[2] * x ** 2

def func_3rd_degree(x, *params):
    return params[0] + params[1] * x + params[2] * x ** 2 + params[3] * x ** 3
def func_exp(x, *params):
    # Limit the exponential argument to avoid overflow
    # Clip values to prevent overflow
    capped_arg = np.clip(params[2] * x, -700, 700)
    return params[0] + params[1] * np.exp(capped_arg)

def func_gauss(x, *params):
    return params[0] + params[1] * np.exp(-0.5 * ((x - params[2]) / params[3]) ** 2)

# Main function
def main(npz_path: str, i_donor: int) -> None:
    # Load data
    data = np.load(npz_path)
    if "aggr_dlc" not in data:
        print("Key 'aggr_dlc' not found in the npz file.")
        print("Available keys:", data.keys())
        return

    mat = data["aggr_dlc"]
    mat = mat[i_donor, :]
    print(f"Data shape: {mat.shape}, type: {type(mat)}")

    # Define kernel sizes for convolution
    kernel_sizes = np.linspace(1000, 20001, 9, dtype=np.uint32)

    fitting_functions = {
        "2nd_degree": (func_2nd_degree, [np.mean(mat), 1, 0.01]),
        "3rd_degree": (func_3rd_degree, [np.mean(mat), 1, 1, 0.01]),
        "exp": (func_exp, [np.min(mat), np.max(mat) - np.min(mat), -0.01]),
        "gauss": (func_gauss, [np.min(mat), np.max(mat) - np.min(mat), np.argmax(mat), len(mat) // 4]),
    }
    # Prepare for plotting
    fig, axes = plt.subplots(3, 3, figsize=(24, 16))
    axes = axes.flatten()

    for idx, kernel_size in enumerate(kernel_sizes):
        if idx >= len(axes):
            break

        kernel = np.ones(kernel_size) / kernel_size  # Create 1D convolution kernel
        try:
            # Apply convolution to smooth the data
            convolved_data = convolve(mat, kernel, mode='same')
            function_scores = {}

            # Fit each function and calculate MSE
            for name, (func, p0) in fitting_functions.items():
                try:
                    # Perform curve fitting
                    popt, _ = curve_fit(func, np.arange(len(convolved_data)), convolved_data, p0=p0, maxfev=10000)

                    # Calculate MSE between the fitted data and the convolved data
                    fitted_data = func(np.arange(len(convolved_data)), *popt)
                    mse = np.mean((convolved_data - fitted_data) ** 2)
                    function_scores[name] = (mse, popt)

                except Exception as e:
                    print(f"Fitting failed for {name} with kernel size {kernel_size}: {e}")
                    function_scores[name] = (np.inf, None)

            # Select the best fitting function based on the lowest MSE
            best_function = min(function_scores, key=lambda k: function_scores[k][0])
            best_mse, best_params = function_scores[best_function]

            # Plot the results for this kernel size
            ax = axes[idx]
            ax.plot(
                np.arange(len(convolved_data)),
                convolved_data,
                label="Convolved Data",
                color="black",
                linewidth=1,
            )

            for name, (mse, popt) in function_scores.items():
                if mse < np.inf:
                    fitted_data = fitting_functions[name][0](np.arange(len(convolved_data)), *popt)
                    ax.plot(
                        np.arange(len(convolved_data)),
                        fitted_data,
                        label=f"{name} (MSE: {mse:.3e})",
                        linestyle="--",
                    )

            ax.set_title(f"Kernel Size: {kernel_size}\nBest: {best_function} (MSE: {best_mse:.3e})\nParams: {best_params}")
            ax.set_xlabel("Data Points")
            ax.set_ylabel("Value")
            ax.legend(fontsize="small")

        except Exception as e:
            print(f"Failed for kernel size {kernel_size}: {e}")

    # Adjust layout and show plot
    plt.tight_layout()
    plt.show()
if __name__ == "__main__":
    main("/mnt/56659411-fe0d-40c1-862a-8e4becb9acd8/data/genomatch/IFB/LYS2-8894809884/93849376/LY/records/LY_aggregated.npz", 0)
