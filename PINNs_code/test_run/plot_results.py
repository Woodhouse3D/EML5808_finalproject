import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["font.family"] = "DejaVu Sans"


def _read_rows(path, required_columns):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("{} has no header row".format(path))
        missing = sorted(set(required_columns) - set(reader.fieldnames))
        if missing:
            raise ValueError(
                "{} is missing columns: {}".format(path, ", ".join(missing))
            )
        return list(reader)


def _number(row, path, row_number, column):
    try:
        value = float(row[column])
    except (TypeError, ValueError):
        raise ValueError(
            "{} row {} column {!r} must contain a number; got {!r}".format(
                path, row_number, column, row[column]
            )
        )
    if not math.isfinite(value):
        raise ValueError(
            "{} row {} column {!r} must be finite".format(
                path, row_number, column
            )
        )
    return value


def _plot_training_history(model_folder, plot_folder):
    history_path = model_folder / "training_history.csv"
    rows = _read_rows(history_path, ("epoch", "total_loss"))
    if not rows:
        print("Skipping training-loss graph: no epoch history found in {}".format(history_path))
        return None

    epochs = [
        _number(row, history_path, row_number, "epoch")
        for row_number, row in enumerate(rows, start=2)
    ]
    losses = [
        _number(row, history_path, row_number, "total_loss")
        for row_number, row in enumerate(rows, start=2)
    ]

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        epochs,
        losses,
        color="tab:blue",
        linewidth=1.5,
        marker="o",
        markersize=5,
    )
    if all(loss > 0 for loss in losses):
        axis.set_yscale("log")
    if len(epochs) == 1:
        axis.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
        axis.annotate(
            "{:.4g}".format(losses[0]),
            (epochs[0], losses[0]),
            xytext=(8, 8),
            textcoords="offset points",
        )
        axis.set_title("Training loss vs. epoch (one epoch recorded)")
    else:
        axis.set_title("Training loss vs. epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Total training loss")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    output_path = plot_folder / "training_loss_vs_epoch.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _same_location(row, location, path, row_number, tolerance_mm=1e-3):
    coordinates = [
        _number(row, path, row_number, column)
        for column in ("x_mm", "y_mm", "z_mm")
    ]
    return all(
        abs(actual - expected) <= tolerance_mm
        for actual, expected in zip(coordinates, location)
    )


def _plot_sensor_temperature(sensor_id, thermocouple_rows, fem_rows, plot_folder):
    validation_folder = plot_folder.parent / "validation"
    tc_path = validation_folder / "thermocouple_predictions.csv"
    fem_path = validation_folder / "fem_predictions.csv"
    first_row = thermocouple_rows[0]
    location = tuple(
        _number(first_row, tc_path, 2, column)
        for column in ("x_mm", "y_mm", "z_mm")
    )

    for row_number, row in enumerate(thermocouple_rows[1:], start=3):
        row_location = tuple(
            _number(row, tc_path, row_number, column)
            for column in ("x_mm", "y_mm", "z_mm")
        )
        if any(abs(actual - expected) > 1e-3 for actual, expected in zip(row_location, location)):
            raise ValueError(
                "Thermocouple {!r} has changing coordinates; cannot plot one fixed point".format(
                    sensor_id
                )
            )

    matching_fem = [
        row for row_number, row in enumerate(fem_rows, start=2)
        if _same_location(row, location, fem_path, row_number)
    ]

    predictions_by_time = {}
    for row_number, row in enumerate(thermocouple_rows, start=2):
        time_s = _number(row, tc_path, row_number, "time_s")
        predictions_by_time[round(time_s, 9)] = _number(
            row, tc_path, row_number, "predicted_C"
        )
    for row_number, row in enumerate(matching_fem, start=2):
        time_s = _number(row, fem_path, row_number, "time_s")
        predictions_by_time[round(time_s, 9)] = _number(
            row, fem_path, row_number, "predicted_C"
        )

    figure, axis = plt.subplots(figsize=(9, 5))
    prediction_times = sorted(predictions_by_time)
    axis.plot(
        prediction_times,
        [predictions_by_time[time_s] for time_s in prediction_times],
        label="PINN prediction",
        color="tab:blue",
        linewidth=1.8,
    )

    tc_points = sorted(
        (
            _number(row, tc_path, row_number, "time_s"),
            _number(row, tc_path, row_number, "measured_C"),
        )
        for row_number, row in enumerate(thermocouple_rows, start=2)
    )
    axis.plot(
        [point[0] for point in tc_points],
        [point[1] for point in tc_points],
        label="Thermocouple experiment",
        color="tab:orange",
        marker="o",
        markersize=3,
        linewidth=1.2,
    )
    held_out_points = sorted(
        (
            _number(row, tc_path, row_number, "time_s"),
            _number(row, tc_path, row_number, "measured_C"),
        )
        for row_number, row in enumerate(thermocouple_rows, start=2)
        if row.get("split") == "held-out"
    )
    if held_out_points:
        axis.scatter(
            [point[0] for point in held_out_points],
            [point[1] for point in held_out_points],
            label="Held-out thermocouple data",
            marker="s",
            facecolors="none",
            edgecolors="tab:red",
            linewidths=1.3,
            zorder=4,
        )

    if matching_fem:
        fem_points = sorted(
            (
                _number(row, fem_path, row_number, "time_s"),
                _number(row, fem_path, row_number, "measured_C"),
            )
            for row_number, row in enumerate(matching_fem, start=2)
        )
        axis.plot(
            [point[0] for point in fem_points],
            [point[1] for point in fem_points],
            label="FEM simulation",
            color="tab:green",
            marker=".",
            markersize=4,
            linewidth=1.1,
        )
    else:
        print(
            "No FEM simulation point matches thermocouple {!r}; "
            "plotting the PINN and thermocouple only.".format(sensor_id)
        )

    axis.set_title("{} temperature vs. time".format(sensor_id))
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Temperature (°C)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    safe_sensor_id = re.sub(r"[^A-Za-z0-9._-]+", "_", sensor_id)
    output_path = plot_folder / "temperature_{}_vs_time.png".format(safe_sensor_id)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def generate_plots(model_folder):
    model_folder = Path(model_folder)
    if not model_folder.is_dir():
        raise FileNotFoundError("Model folder not found: {}".format(model_folder))

    validation_folder = model_folder / "validation"
    plot_folder = model_folder / "plots"
    plot_folder.mkdir(parents=True, exist_ok=True)
    created = []

    history_plot = _plot_training_history(model_folder, plot_folder)
    if history_plot is not None:
        created.append(history_plot)

    tc_path = validation_folder / "thermocouple_predictions.csv"
    tc_rows = _read_rows(
        tc_path,
        (
            "measurement_id", "time_s", "x_mm", "y_mm", "z_mm",
            "measured_C", "predicted_C",
        ),
    )
    fem_path = validation_folder / "fem_predictions.csv"
    fem_rows = _read_rows(
        fem_path,
        ("time_s", "x_mm", "y_mm", "z_mm", "measured_C", "predicted_C"),
    )

    if not tc_rows:
        print("Skipping temperature graphs: no thermocouple predictions found in {}".format(tc_path))
    else:
        rows_by_sensor = {}
        for row in tc_rows:
            rows_by_sensor.setdefault(row["measurement_id"], []).append(row)
        for sensor_id, sensor_rows in sorted(rows_by_sensor.items()):
            created.append(
                _plot_sensor_temperature(
                    sensor_id, sensor_rows, fem_rows, plot_folder
                )
            )

    if created:
        print("Graphs saved to {}".format(plot_folder))
        for path in created:
            print("  {}".format(path.name))
    return created


def _latest_model_folder():
    candidates = [
        path for path in Path.cwd().glob("network_*")
        if path.is_dir()
    ]
    if not candidates:
        raise FileNotFoundError(
            "No network_* model folder found in {}".format(Path.cwd())
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main():
    parser = argparse.ArgumentParser(
        description="Graph training loss and thermocouple temperature comparisons."
    )
    parser.add_argument(
        "model_folder",
        nargs="?",
        help="Training output folder (defaults to the most recently modified network_* folder)",
    )
    args = parser.parse_args()
    model_folder = Path(args.model_folder) if args.model_folder else _latest_model_folder()
    generate_plots(model_folder)


if __name__ == "__main__":
    main()
