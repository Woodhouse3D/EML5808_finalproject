from validation import main
from plot_results import generate_plots


if __name__ == "__main__":
    model_folder = main()
    generate_plots(model_folder)