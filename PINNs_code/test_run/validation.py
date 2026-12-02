import csv
import math
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import yaml

from ThermoPINNs import EquationClass


PROCESS_FIELDS = (
    "power_kw",
    "travel_speed_m_s",
    "goldak_a_mm",
    "goldak_b_mm",
    "goldak_cf_mm",
    "goldak_cr_mm",
)


@contextmanager
def _read_csv(path, required_columns):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("{} has no header row".format(path))
        missing = sorted(set(required_columns) - set(reader.fieldnames))
        if missing:
            raise ValueError("{} is missing columns: {}".format(path, ", ".join(missing)))
        yield reader.fieldnames, reader


def _csv_has_data_rows(path, required_columns):
    with _read_csv(path, required_columns) as (_, reader):
        return next(reader, None) is not None


def _number(value, path, row_number, column):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            "{} row {} column {!r} must contain a number; got {!r}".format(
                path, row_number, column, value
            )
        )
    if not math.isfinite(result):
        raise ValueError(
            "{} row {} column {!r} must be finite".format(path, row_number, column)
        )
    return result


def _resolve_path(config_path, configured_path):
    path = Path(configured_path)
    return path if path.is_absolute() else config_path.parent / path


def _load_settings(config_path):
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("{} must contain a YAML mapping".format(config_path))

    process = config.get("process")
    files = config.get("files")
    if not isinstance(process, dict) or not isinstance(files, dict):
        raise ValueError("validation config must define 'process' and 'files' mappings")

    for key in PROCESS_FIELDS:
        if key not in process or process[key] is None:
            raise ValueError(
                "Set process.{} in {}".format(key, config_path)
            )
        process[key] = float(process[key])
        if not math.isfinite(process[key]):
            raise ValueError("process.{} must be finite".format(key))

    if process["power_kw"] <= 0 or process["travel_speed_m_s"] <= 0:
        raise ValueError("power_kw and travel_speed_m_s must be positive")
    for key in PROCESS_FIELDS[2:]:
        if process[key] <= 0:
            raise ValueError("{} must be positive".format(key))

    if "time_zero_s" not in config or config["time_zero_s"] is None:
        raise ValueError("Set time_zero_s in {}".format(config_path))
    config["time_zero_s"] = float(config["time_zero_s"])
    if not math.isfinite(config["time_zero_s"]):
        raise ValueError("time_zero_s must be finite")

    source_files = {
        "thermocouples": ("thermocouples_csv", "thermocouple_locations_csv"),
        "thermal_camera": ("thermal_camera_csv",),
        "fem": ("fem_nodes_csv", "fem_temperatures_csv"),
    }
    skipped_sources = {}
    for source, keys in source_files.items():
        unconfigured = [key for key in keys if not files.get(key)]
        if unconfigured:
            reason = "file path(s) not configured: {}".format(", ".join(unconfigured))
        else:
            resolved_paths = {
                key: _resolve_path(config_path, files[key])
                for key in keys
            }
            missing = [
                "{} ({})".format(key, path)
                for key, path in resolved_paths.items()
                if not path.is_file()
            ]
            if missing:
                reason = "file(s) not found: {}".format(", ".join(missing))
            else:
                files.update(resolved_paths)
                continue

        for key in keys:
            files[key] = None
        skipped_sources[source] = reason
    config["_skipped_sources"] = skipped_sources
    return config


def _validate_process_range(equation, process):
    values = [
        process["power_kw"],
        process["travel_speed_m_s"],
        process["goldak_a_mm"],
        process["goldak_b_mm"],
        process["goldak_cf_mm"],
        process["goldak_cr_mm"],
    ]
    for parameter_index, value in enumerate(values, start=2):
        lower, upper = equation.parameters_values[parameter_index].tolist()
        tolerance = np.finfo(np.float32).eps * max(abs(lower), abs(upper))
        if value < lower - tolerance or value > upper + tolerance:
            raise ValueError(
                "Process parameter {} = {} is outside the trained range [{}, {}]. "
                "Update the validation setting or retrain with a range covering it.".format(
                    PROCESS_FIELDS[parameter_index - 2], value, lower, upper
                )
            )
        if value < lower:
            process[PROCESS_FIELDS[parameter_index - 2]] = lower
        elif value > upper:
            process[PROCESS_FIELDS[parameter_index - 2]] = upper


def _time_to_model(time_s, time_zero_s, speed_m_s, track_length_mm):
    return (time_s - time_zero_s) * speed_m_s * 1000.0 / track_length_mm


def _check_model_point(equation, process, config, time_s, x, y, z, context):
    model_time = _time_to_model(
        time_s,
        config["time_zero_s"],
        process["travel_speed_m_s"],
        equation.vm,
    )
    point = [model_time, x, y, z]
    extrema = equation.extrema_values[:4]
    for index, value in enumerate(point):
        lower, upper = extrema[index].tolist()
        tolerance = np.finfo(np.float32).eps * max(abs(lower), abs(upper))
        if value < lower - tolerance or value > upper + tolerance:
            labels = ("normalized time", "x", "y", "z")
            raise ValueError(
                "{} maps to {}={} outside the trained domain [{}, {}]".format(
                    context, labels[index], value, lower, upper
                )
            )
    return model_time


def load_validation_data(config_file):
    config_path = Path(config_file).resolve()
    config = _load_settings(config_path)
    skipped_sources = config.pop("_skipped_sources")
    equation = EquationClass()
    _validate_process_range(equation, config["process"])
    process = config["process"]
    files = config["files"]

    tc_time_column = config.get("thermocouple_time_column", "time_s")
    thermocouples = []
    if files["thermocouples_csv"] is not None:
        if not _csv_has_data_rows(files["thermocouples_csv"], (tc_time_column,)):
            skipped_sources["thermocouples"] = "measurement CSV contains no data rows"
        else:
            locations = {}
            with _read_csv(
                files["thermocouple_locations_csv"],
                ("sensor_id", "x_mm", "y_mm", "z_mm"),
            ) as (_, location_reader):
                for row_number, row in enumerate(location_reader, start=2):
                    sensor_id = (row["sensor_id"] or "").strip()
                    if not sensor_id:
                        raise ValueError("Thermocouple locations row {} has an empty sensor_id".format(row_number))
                    if sensor_id in locations:
                        raise ValueError("Duplicate sensor_id {!r} in {}".format(sensor_id, files["thermocouple_locations_csv"]))
                    missing_coordinates = [
                        column for column in ("x_mm", "y_mm", "z_mm")
                        if row[column] is None or not row[column].strip()
                    ]
                    if missing_coordinates:
                        raise ValueError(
                            "Thermocouple location incomplete in {} row {} for sensor {!r}: "
                            "blank coordinate(s) {}. Fill these in millimeters using the model "
                            "coordinate system. Training was not started.".format(
                                files["thermocouple_locations_csv"],
                                row_number,
                                sensor_id,
                                ", ".join(missing_coordinates),
                            )
                        )
                    locations[sensor_id] = tuple(
                        _number(row[column], files["thermocouple_locations_csv"], row_number, column)
                        for column in ("x_mm", "y_mm", "z_mm")
                    )
            if not locations:
                raise ValueError("No thermocouple locations found")

            with _read_csv(files["thermocouples_csv"], (tc_time_column,)) as (tc_fields, tc_reader):
                tc_sensor_columns = [column for column in tc_fields if column != tc_time_column]
                if not tc_sensor_columns:
                    raise ValueError("Thermocouple CSV must have one temperature column per sensor")
                unknown_sensors = sorted(set(tc_sensor_columns) - set(locations))
                if unknown_sensors:
                    raise ValueError(
                        "Missing coordinates for thermocouple columns: {}".format(", ".join(unknown_sensors))
                    )
                for row_number, row in enumerate(tc_reader, start=2):
                    time_s = _number(row[tc_time_column], files["thermocouples_csv"], row_number, tc_time_column)
                    for sensor_id in tc_sensor_columns:
                        temperature = _number(row[sensor_id], files["thermocouples_csv"], row_number, sensor_id)
                        x, y, z = locations[sensor_id]
                        model_time = _check_model_point(
                            equation, process, config, time_s, x, y, z,
                            "Thermocouple {} at row {}".format(sensor_id, row_number),
                        )
                        thermocouples.append((sensor_id, time_s, model_time, x, y, z, temperature))

    camera = []
    if files["thermal_camera_csv"] is not None:
        camera_columns = ("time_s", "x_mm", "y_mm", "z_mm", "temperature_C")
        if not _csv_has_data_rows(files["thermal_camera_csv"], camera_columns):
            skipped_sources["thermal_camera"] = "CSV contains no data rows"
        else:
            with _read_csv(
                files["thermal_camera_csv"],
                camera_columns,
            ) as (_, camera_reader):
                for row_number, row in enumerate(camera_reader, start=2):
                    time_s, x, y, z, temperature = (
                        _number(row[column], files["thermal_camera_csv"], row_number, column)
                        for column in camera_columns
                    )
                    model_time = _check_model_point(
                        equation, process, config, time_s, x, y, z,
                        "Thermal-camera row {}".format(row_number),
                    )
                    camera.append((str(row_number - 1), time_s, model_time, x, y, z, temperature))

    nodes = {}
    fem_count = 0
    if files["fem_nodes_csv"] is not None:
        node_columns = ("node_id", "x_mm", "y_mm", "z_mm")
        temperature_columns = ("time_s", "node_id", "temperature_C")
        has_nodes = _csv_has_data_rows(files["fem_nodes_csv"], node_columns)
        has_temperatures = _csv_has_data_rows(
            files["fem_temperatures_csv"], temperature_columns
        )
        if not has_nodes and not has_temperatures:
            skipped_sources["fem"] = "node and temperature CSVs contain no data rows"
        elif not has_nodes or not has_temperatures:
            raise ValueError(
                "FEM validation requires data rows in both node and temperature CSVs"
            )
        else:
            with _read_csv(files["fem_nodes_csv"], node_columns) as (_, nodes_reader):
                for row_number, row in enumerate(nodes_reader, start=2):
                    node_id = (row["node_id"] or "").strip()
                    if not node_id:
                        raise ValueError("FEM nodes row {} has an empty node_id".format(row_number))
                    if node_id in nodes:
                        raise ValueError("Duplicate FEM node_id {!r}".format(node_id))
                    nodes[node_id] = tuple(
                        _number(row[column], files["fem_nodes_csv"], row_number, column)
                        for column in ("x_mm", "y_mm", "z_mm")
                    )

            with _read_csv(
                files["fem_temperatures_csv"], temperature_columns
            ) as (_, fem_reader):
                for row_number, row in enumerate(fem_reader, start=2):
                    node_id = (row["node_id"] or "").strip()
                    if node_id not in nodes:
                        raise ValueError(
                            "FEM temperature row {} references unknown node_id {!r}".format(row_number, node_id)
                        )
                    time_s = _number(row["time_s"], files["fem_temperatures_csv"], row_number, "time_s")
                    _number(
                        row["temperature_C"], files["fem_temperatures_csv"], row_number, "temperature_C"
                    )
                    x, y, z = nodes[node_id]
                    _check_model_point(
                        equation, process, config, time_s, x, y, z,
                        "FEM node {} at row {}".format(node_id, row_number),
                    )
                    fem_count += 1

    for source, reason in skipped_sources.items():
        print("Skipping {} validation: {}".format(source, reason))

    return {
        "config": config,
        "equation": equation,
        "thermocouples": thermocouples,
        "camera": camera,
        "nodes": nodes,
        "fem_count": fem_count,
        "skipped_sources": skipped_sources,
    }


def _model_input(equation, process, config, records):
    parameter_ranges = equation.parameters_values
    parameter_midpoints = parameter_ranges[:2].mean(dim=1).tolist()
    inputs = []
    for record in records:
        _, _, model_time, x, y, z, _ = record
        inputs.append(
            [
                model_time, x, y, z,
                parameter_midpoints[0], parameter_midpoints[1],
                process["power_kw"], process["travel_speed_m_s"],
                process["goldak_a_mm"], process["goldak_b_mm"],
                process["goldak_cf_mm"], process["goldak_cr_mm"],
            ]
        )
    return torch.tensor(inputs, dtype=torch.float32)


def _split_thermocouple_records(records, holdout_every_nth):
    if holdout_every_nth < 2:
        raise ValueError("holdout_every_nth_measurement must be at least 2")
    counts = defaultdict(int)
    training_records = []
    held_out_records = []
    for record in records:
        sensor_id = record[0]
        sensor_index = counts[sensor_id]
        counts[sensor_id] += 1
        if sensor_index % holdout_every_nth == 0:
            held_out_records.append(record)
        else:
            training_records.append(record)
    if records and (not training_records or not held_out_records):
        raise ValueError("Thermocouple training split must include training and held-out samples")
    return training_records, held_out_records


def _write_source_results(
    model, equation, config, records, output_path, batch_size=8192,
    aggregate_as=None, training_measurement_keys=None,
):
    process = config["process"]
    metrics = defaultdict(lambda: {"count": 0, "absolute": 0.0, "squared": 0.0, "max": 0.0})
    output_fields = (
        "measurement_id", "time_s", "x_mm", "y_mm", "z_mm",
        "measured_C", "predicted_C", "error_C", "split",
    )
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        for offset in range(0, len(records), batch_size):
            batch = records[offset:offset + batch_size]
            inputs = _model_input(equation, process, config, batch).to(equation.device)
            with torch.no_grad():
                predictions = model(inputs).reshape(-1).cpu().numpy() * equation.umax
            if not np.isfinite(predictions).all():
                raise ValueError("PINN produced a non-finite temperature in {}".format(output_path))
            for record, prediction in zip(batch, predictions):
                measurement_id, time_s, _, x, y, z, measured = record
                error = float(prediction) - measured
                metric_id = aggregate_as if aggregate_as is not None else measurement_id
                if training_measurement_keys is None:
                    split = "validation"
                elif (measurement_id, round(time_s, 9)) in training_measurement_keys:
                    split = "training"
                else:
                    split = "held-out"
                if split != "training":
                    entry = metrics[metric_id]
                    entry["count"] += 1
                    entry["absolute"] += abs(error)
                    entry["squared"] += error * error
                    entry["max"] = max(entry["max"], abs(error))
                writer.writerow({
                    "measurement_id": measurement_id,
                    "time_s": time_s,
                    "x_mm": x,
                    "y_mm": y,
                    "z_mm": z,
                    "measured_C": measured,
                    "predicted_C": float(prediction),
                    "error_C": error,
                    "split": split,
                })
    return metrics


def _fem_records(data):
    files = data["config"]["files"]
    nodes = data["nodes"]
    with files["fem_temperatures_csv"].open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        for row_number, row in enumerate(reader, start=2):
            node_id = row["node_id"].strip()
            x, y, z = nodes[node_id]
            time_s = float(row["time_s"])
            model_time = _time_to_model(
                time_s,
                data["config"]["time_zero_s"],
                data["config"]["process"]["travel_speed_m_s"],
                data["equation"].vm,
            )
            yield (
                node_id, time_s, model_time, x, y, z, float(row["temperature_C"])
            )


def _write_fem_results(model, data, output_path, batch_size=8192):
    equation = data["equation"]
    config = data["config"]
    process = config["process"]
    metrics = defaultdict(lambda: {"count": 0, "absolute": 0.0, "squared": 0.0, "max": 0.0})
    fields = (
        "measurement_id", "time_s", "x_mm", "y_mm", "z_mm",
        "measured_C", "predicted_C", "error_C",
    )
    records = []
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        def flush():
            if not records:
                return
            inputs = _model_input(equation, process, config, records).to(equation.device)
            with torch.no_grad():
                predictions = model(inputs).reshape(-1).cpu().numpy() * equation.umax
            if not np.isfinite(predictions).all():
                raise ValueError("PINN produced a non-finite temperature in FEM comparison")
            for record, prediction in zip(records, predictions):
                node_id, time_s, _, x, y, z, measured = record
                error = float(prediction) - measured
                for metric_id in ("all FEM points", "time_s={:.9g}".format(time_s)):
                    entry = metrics[metric_id]
                    entry["count"] += 1
                    entry["absolute"] += abs(error)
                    entry["squared"] += error * error
                    entry["max"] = max(entry["max"], abs(error))
                writer.writerow({
                    "measurement_id": node_id,
                    "time_s": time_s,
                    "x_mm": x,
                    "y_mm": y,
                    "z_mm": z,
                    "measured_C": measured,
                    "predicted_C": float(prediction),
                    "error_C": error,
                })
            records.clear()

        for record in _fem_records(data):
            records.append(record)
            if len(records) >= batch_size:
                flush()
        flush()
    return metrics


def _summary_rows(source, metrics):
    rows = []
    for measurement_id, values in sorted(metrics.items()):
        count = values["count"]
        rows.append({
            "source": source,
            "measurement_id": measurement_id,
            "n": count,
            "mae_C": values["absolute"] / count,
            "rmse_C": math.sqrt(values["squared"] / count),
            "max_abs_error_C": values["max"],
        })
    return rows


def run_validation(
    model_folder, data, output_folder=None, training_measurement_keys=None
):
    model_folder = Path(model_folder)
    model_path = model_folder / "model_full.pkl"
    if not model_path.is_file():
        raise FileNotFoundError("Trained model not found: {}".format(model_path))
    output_folder = Path(output_folder) if output_folder else model_folder / "validation"
    output_folder.mkdir(parents=True, exist_ok=True)

    equation = data["equation"]
    equation.device = torch.device("cpu")
    try:
        model = torch.load(str(model_path), map_location=equation.device, weights_only=False)
    except TypeError:
        model = torch.load(str(model_path), map_location=equation.device)
    model = model.to(equation.device).eval()
    if getattr(model, "input_dimension", None) != 12:
        raise ValueError(
            "Checkpoint input dimension must be 12 for this WAAM equation; got {}".format(
                getattr(model, "input_dimension", None)
            )
        )

    summary = []
    tc_records = data["thermocouples"]
    if tc_records:
        tc_path = output_folder / "thermocouple_predictions.csv"
        summary.extend(_summary_rows(
            "thermocouple",
            _write_source_results(
                model,
                equation,
                data["config"],
                tc_records,
                tc_path,
                training_measurement_keys=training_measurement_keys,
            ),
        ))

    if data["camera"]:
        camera_path = output_folder / "thermal_camera_predictions.csv"
        summary.extend(_summary_rows(
            "thermal_camera",
            _write_source_results(
                model, equation, data["config"], data["camera"], camera_path,
                aggregate_as="all camera samples",
            ),
        ))

    if data["fem_count"]:
        fem_path = output_folder / "fem_predictions.csv"
        summary.extend(_summary_rows(
            "fem",
            _write_fem_results(model, data, fem_path),
        ))

    summary_path = output_folder / "validation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("source", "measurement_id", "n", "mae_C", "rmse_C", "max_abs_error_C"),
        )
        writer.writeheader()
        writer.writerows(summary)
    print("Validation complete. Results saved to {}".format(output_folder))
    for row in summary:
        print(
            "{source} / {measurement_id}: n={n}, MAE={mae_C:.3f} C, "
            "RMSE={rmse_C:.3f} C, max |error|={max_abs_error_C:.3f} C".format(**row)
        )
    return summary_path


def main():
    config_file = Path(__file__).with_name("validation_config.yaml")
    print("Checking validation data before training...")
    try:
        data = load_validation_data(config_file)
    except (FileNotFoundError, ValueError) as exc:
        print("Validation setup error: {}".format(exc), file=sys.stderr)
        raise SystemExit(2)
    print("Validation preflight complete.")
    if not data["thermocouples"] and not data["camera"] and not data["fem_count"]:
        print("No validation measurements are available; training will proceed without validation metrics.")

    training_settings = data["config"].get("training", {})
    if not isinstance(training_settings, dict):
        raise ValueError("validation_config.yaml 'training' must be a mapping")
    use_experimental_thermocouples = training_settings.get(
        "use_experimental_thermocouples", False
    )
    if not isinstance(use_experimental_thermocouples, bool):
        raise ValueError("training.use_experimental_thermocouples must be true or false")

    training_data = None
    training_measurement_keys = None
    if use_experimental_thermocouples and data["thermocouples"]:
        holdout_every_nth = int(
            training_settings.get("holdout_every_nth_measurement", 5)
        )
        training_records, held_out_records = _split_thermocouple_records(
            data["thermocouples"], holdout_every_nth
        )
        training_data = (
            _model_input(
                data["equation"],
                data["config"]["process"],
                data["config"],
                training_records,
            ),
            torch.tensor(
                [record[-1] for record in training_records],
                dtype=torch.float32,
            ).reshape(-1, 1),
        )
        training_measurement_keys = {
            (record[0], round(record[1], 9)) for record in training_records
        }
        print(
            "Using {} experimental thermocouple samples for training; "
            "{} samples are held out for evaluation.".format(
                len(training_records), len(held_out_records)
            )
        )

    from ThermoPINNs.PINNS import pinns_run

    model_folder = pinns_run(training_data=training_data)
    run_validation(
        model_folder,
        data,
        training_measurement_keys=training_measurement_keys,
    )
    return model_folder


if __name__ == "__main__":
    main()
