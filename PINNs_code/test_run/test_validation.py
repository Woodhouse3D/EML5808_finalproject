import csv
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from ThermoPINNs import EquationClass
from ThermoPINNs.FitClass import fit
from ThermoPINNs.ModClass import Pinns
from ThermoPINNs.PINNS import _create_optimizer
from plot_results import generate_plots
from validation import (
    _check_model_point,
    _model_input,
    _split_thermocouple_records,
    _time_to_model,
    _validate_process_range,
    load_validation_data,
    run_validation,
)


class ConstantModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dimension = 12

    def forward(self, inputs):
        return torch.full((inputs.shape[0], 1), 0.1, device=inputs.device)


class ValidationTests(unittest.TestCase):
    def test_lbfgs_uses_configured_iterations_per_optimizer_step(self):
        model = torch.nn.Linear(1, 1)

        optimizer = _create_optimizer(model.parameters(), "LBFGS", 50)

        self.assertEqual(optimizer.param_groups[0]["max_iter"], 50)

    def test_pinn_normalizes_input_bounds_to_minus_one_and_one(self):
        network_properties = {
            "hidden_layers": 1,
            "neurons": 4,
            "residual_parameter": 1.0,
            "kernel_regularizer": 2,
            "regularization_parameter": 0.0,
            "epochs": 1,
            "activation": "sin",
            "optimizer": "LBFGS",
        }
        extrema = torch.tensor([[0.0, 10.0], [-4.0, 4.0]])
        model = Pinns(2, 1, network_properties, extrema)

        normalized = model.normalize_inputs(torch.tensor([
            [0.0, -4.0],
            [5.0, 0.0],
            [10.0, 4.0],
        ]))

        torch.testing.assert_close(
            normalized,
            torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]]),
        )

    def test_pinn_input_normalization_preserves_physical_derivatives(self):
        network_properties = {
            "hidden_layers": 1,
            "neurons": 4,
            "residual_parameter": 1.0,
            "kernel_regularizer": 2,
            "regularization_parameter": 0.0,
            "epochs": 1,
            "activation": "sin",
            "optimizer": "LBFGS",
        }
        extrema = torch.tensor([[0.0, 10.0], [-4.0, 4.0]])
        model = Pinns(2, 1, network_properties, extrema)
        inputs = torch.tensor([[2.5, 1.0]], requires_grad=True)

        gradients = torch.autograd.grad(
            model.normalize_inputs(inputs).sum(), inputs
        )[0]

        torch.testing.assert_close(gradients, torch.tensor([[0.2, 0.25]]))

    def test_thermal_boundaries_exclude_air_and_bounding_box_top(self):
        equation = EquationClass()
        boundary_points, boundary_targets = equation.add_boundary_points(8, 128)

        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seen_points = []

            def forward(self, inputs):
                self.seen_points.append(inputs.detach().clone())
                return inputs[:, 1:4].sum(dim=1, keepdim=True)

        model = RecordingModel()
        predicted = []
        targets = []
        equation.apply_bc(
            model, boundary_points, boundary_targets, predicted, targets
        )

        applied_points = torch.cat(model.seen_points)
        self.assertTrue(equation.material_active_mask(applied_points).all())
        self.assertFalse(
            torch.any(applied_points[:, 3] == equation.extrema_values[3, 1])
        )
        self.assertEqual(len(predicted), 7)

    def test_exposed_surface_flux_has_outward_sign_and_mm_units(self):
        equation = EquationClass()
        points = torch.zeros((2, 12))
        points[:, 0] = 0.5
        points[:, 3] = equation.extrema_values[3, 0]
        points[:, 2] = 0.0
        temperature_c = 100.0
        conductivity = equation.conductivity(
            torch.full((2,), temperature_c / equation.umax)
        )
        ambient_k = equation.ambient_temperature_c + 273.15
        surface_k = temperature_c + 273.15
        heat_flux_w_mm2 = (
            equation.convection_coefficient_w_m2k
            * (temperature_c - equation.ambient_temperature_c)
            + equation.surface_emissivity
            * equation.stefan_boltzmann_w_m2k4
            * (surface_k ** 4 - ambient_k ** 4)
        ) / 1e6
        slope = heat_flux_w_mm2 / (conductivity * equation.umax)

        class LinearTemperature(torch.nn.Module):
            def forward(self, inputs):
                return temperature_c / equation.umax + slope * (
                    inputs[:, 3:4] - equation.extrema_values[3, 0]
                )

        residual = equation._planar_heat_flux_residual(
            LinearTemperature(), points, space_dimension=2, boundary=0
        )

        torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-6, rtol=0)

    def test_full_negative_y_face_uses_contact_heat_flux(self):
        equation = EquationClass()
        points = torch.zeros((2, 12))
        points[:, 0] = 0.5
        points[:, 2] = equation.extrema_values[2, 0]
        temperature_c = 100.0
        conductivity = equation.conductivity(
            torch.full((2,), temperature_c / equation.umax)
        )
        heat_flux_w_mm2 = (
            equation.contact_conductance_w_m2k
            * (temperature_c - equation.fixture_temperature_c)
            / 1e6
        )
        slope = heat_flux_w_mm2 / (conductivity * equation.umax)

        class LinearTemperature(torch.nn.Module):
            def forward(self, inputs):
                return temperature_c / equation.umax + slope * (
                    inputs[:, 2:3] - equation.extrema_values[2, 0]
                )

        residual = equation._planar_heat_flux_residual(
            LinearTemperature(), points, space_dimension=1, boundary=0
        )

        torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-6, rtol=0)

    def test_substrate_top_flux_excludes_deposited_bead_contact(self):
        equation = EquationClass()
        reference_points = torch.zeros((equation.activation_sample_count, 12))

        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.points = None

            def forward(self, inputs):
                self.points = inputs.detach().clone()
                return 0.1 + 0.001 * inputs[:, 1:2]

        model = RecordingModel()
        equation._substrate_top_surface_residual(model, reference_points)

        points = model.points
        torch_position = equation.track_start_x + equation.vm * points[:, 0]
        on_deposited_bead = (
            (points[:, 1] >= equation.track_start_x)
            & (points[:, 1] <= equation.track_end_x)
            & (points[:, 1] <= torch_position)
            & (points[:, 2].abs() <= equation.bead_width / 2)
        )
        self.assertFalse(on_deposited_bead.any())
        self.assertLess(points.shape[0], equation.activation_sample_count)
        self.assertTrue(equation.material_active_mask(points).all())

    def test_bead_surface_flux_samples_are_deterministic(self):
        equation = EquationClass()
        reference_points = torch.zeros((equation.activation_sample_count, 12))

        class RecordingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.points = []

            def forward(self, inputs):
                self.points.append(inputs.detach().clone())
                return 0.1 + 0.001 * inputs[:, 1:2]

        model = RecordingModel()
        equation._free_surface_residual(model, reference_points)
        equation._free_surface_residual(model, reference_points)

        torch.testing.assert_close(model.points[0], model.points[1])

    def test_fit_records_loss_for_each_epoch(self):
        class SimpleEquation:
            device = torch.device("cpu")

            def apply_bc(self, network, inputs, targets, predictions, actuals):
                predictions.append(network(inputs))
                actuals.append(targets)

            def apply_ic(self, network, inputs, targets, predictions, actuals):
                predictions.append(network(inputs))
                actuals.append(targets)

            def compute_res(self, network, inputs):
                return network(inputs).reshape(-1)

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))
                self.lambda_residual = 1.0
                self.regularization_param = 0.0
                self.kernel_regularizer = 2
                self.num_epochs = 3
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0.05)

            def forward(self, inputs):
                return self.scale * inputs[:, :1]

        points = torch.ones((1, 1))
        targets = torch.zeros((1, 1))
        training_data = type("TrainingData", (), {
            "data_coll": [(points, targets)],
            "data_boundary": [(points, targets)],
            "data_initial_internal": [(points, targets)],
        })()
        history = []

        fit(
            SimpleEquation(),
            SimpleModel(),
            training_data,
            epoch_history=history,
        )

        self.assertEqual([row["epoch"] for row in history], [1, 2, 3])
        self.assertTrue(all(row["total_loss"] > 0 for row in history))

    def test_plot_script_writes_training_and_sensor_graphs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "network_test"
            validation_dir = model_dir / "validation"
            validation_dir.mkdir(parents=True)

            with (model_dir / "training_history.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow(["epoch", "total_loss", "initial_boundary_loss", "pde_loss"])
                writer.writerow([1, 1.0, 0.2, 0.4])
                writer.writerow([2, 0.25, 0.1, 0.08])

            tc_rows = [
                ["T1", 0.0, 32, 0, -9.53, 20, 19, -1],
                ["T1", 1.0, 32, 0, -9.53, 40, 39, -1],
                ["T4", 0.0, 12, 10, -9.53, 25, 24, -1],
                ["T4", 1.0, 12, 10, -9.53, 45, 44, -1],
            ]
            with (validation_dir / "thermocouple_predictions.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow([
                    "measurement_id", "time_s", "x_mm", "y_mm", "z_mm",
                    "measured_C", "predicted_C", "error_C",
                ])
                writer.writerows(tc_rows)

            fem_rows = [
                ["FEM_T1", 0.5, 32, 0, -9.53, 30, 29, -1],
                ["FEM_T4", 0.5, 12, 10, -9.53, 35, 34, -1],
            ]
            with (validation_dir / "fem_predictions.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow([
                    "measurement_id", "time_s", "x_mm", "y_mm", "z_mm",
                    "measured_C", "predicted_C", "error_C",
                ])
                writer.writerows(fem_rows)

            plots = generate_plots(model_dir)

            self.assertEqual(
                {path.name for path in plots},
                {
                    "training_loss_vs_epoch.png",
                    "temperature_T1_vs_time.png",
                    "temperature_T4_vs_time.png",
                },
            )
            self.assertTrue(all(path.stat().st_size > 0 for path in plots))

    def test_waam_bead_geometry_and_torch_activation(self):
        equation = EquationClass()
        expected_extrema = [
            [-0.05, 1.0],
            [-18.8, 82.8],
            [-50.8, 50.8],
            [-9.53, 8.4],
        ]
        for actual_row, expected_row in zip(
            equation.extrema_values[:4].tolist(), expected_extrema
        ):
            for actual, expected in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual, expected, places=5)
        self.assertEqual(equation.bead_width, 6.0)
        self.assertEqual(equation.bead_height, 8.4)
        self.assertEqual(equation.track_start_x, 0.0)
        self.assertEqual(equation.track_end_x, 64.0)
        points = torch.tensor([
            [0.25, 32.0, 0.0, 4.2] + [0.0] * 8,
            [0.75, 32.0, 0.0, 4.2] + [0.0] * 8,
            [0.75, 32.0, 3.1, 0.1] + [0.0] * 8,
            [0.75, 65.0, 0.0, 0.7] + [0.0] * 8,
        ])

        self.assertEqual(
            equation.bead_region_mask(points).tolist(),
            [True, True, False, False],
        )
        self.assertEqual(
            equation.material_active_mask(points).tolist(),
            [False, True, False, False],
        )

    def test_activation_temperature_is_inherited_from_substrate(self):
        equation = EquationClass()

        class HeightDependentModel(torch.nn.Module):
            def forward(self, inputs):
                return (0.1 + inputs[:, 3:4] * 0.01)

        collocation_points = torch.zeros((5, 12))
        activation_residual = equation._activation_temperature_residual(
            HeightDependentModel(), collocation_points
        )

        self.assertEqual(tuple(activation_residual.shape), (5,))
        self.assertTrue(torch.any(activation_residual > 0))

    def test_collocation_sampler_includes_bead_and_heat_source_regions(self):
        equation = EquationClass()
        equation.type_of_points = "random"

        collocation_points, _ = equation.add_collocation_points(90, 128)

        self.assertEqual(tuple(collocation_points.shape), (90, 12))
        self.assertGreater(
            equation.bead_region_mask(collocation_points).sum().item(),
            0,
        )

    def test_time_is_mapped_to_normalized_track_position(self):
        self.assertAlmostEqual(_time_to_model(6.4, 0.0, 0.01, 64.0), 1.0)

    def test_float32_coordinate_boundary_rounding_is_accepted(self):
        equation = EquationClass()
        process = {"travel_speed_m_s": 0.0127}
        config = {"time_zero_s": 0.0}

        model_time = _check_model_point(
            equation, process, config, 0.0, 32.0, 0.0, -9.53, "T1"
        )

        self.assertEqual(model_time, 0.0)

    def test_float32_upper_bound_rounding_is_clamped(self):
        equation = EquationClass()
        process = {
            "power_kw": 3.32,
            "travel_speed_m_s": 0.01,
            "goldak_a_mm": 3.8,
            "goldak_b_mm": 1.2,
            "goldak_cf_mm": 6.0,
            "goldak_cr_mm": 12.0,
        }

        _validate_process_range(equation, process)

        self.assertEqual(
            process["power_kw"],
            equation.parameters_values[2, 1].item(),
        )

    def test_process_value_outside_float32_tolerance_is_rejected(self):
        equation = EquationClass()
        process = {
            "power_kw": 3.321,
            "travel_speed_m_s": 0.01,
            "goldak_a_mm": 3.8,
            "goldak_b_mm": 1.2,
            "goldak_cf_mm": 6.0,
            "goldak_cr_mm": 12.0,
        }

        with self.assertRaisesRegex(ValueError, "outside the trained range"):
            _validate_process_range(equation, process)

    def test_measurement_is_packed_in_model_input_order(self):
        equation = EquationClass()
        process = {
            "power_kw": 2.0,
            "travel_speed_m_s": 0.01,
            "goldak_a_mm": 3.8,
            "goldak_b_mm": 1.2,
            "goldak_cf_mm": 6.0,
            "goldak_cr_mm": 12.0,
        }
        config = {"process": process}
        record = ("TC1", 1.0, 0.25, 4.0, 0.5, 2.0, 100.0)

        model_input = _model_input(equation, process, config, [record])

        self.assertEqual(tuple(model_input.shape), (1, 12))
        self.assertEqual(model_input[0, :4].tolist(), [0.25, 4.0, 0.5, 2.0])
        for actual, expected in zip(
            model_input[0, 6:].tolist(), [2.0, 0.01, 3.8, 1.2, 6.0, 12.0]
        ):
            self.assertAlmostEqual(actual, expected)

    def test_empty_templates_fail_preflight_before_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "validation_config.yaml"
            config.write_text(
                yaml.safe_dump({
                    "time_zero_s": 0.0,
                    "process": {
                        "power_kw": None,
                        "travel_speed_m_s": None,
                        "goldak_a_mm": None,
                        "goldak_b_mm": None,
                        "goldak_cf_mm": None,
                        "goldak_cr_mm": None,
                    },
                    "files": {},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Set process.power_kw"):
                load_validation_data(config)

    def test_blank_thermocouple_coordinates_give_specific_preflight_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            csv_files = {
                "thermocouples.csv": (
                    ["Time", "TC1"],
                    [["0", "100"]],
                ),
                "thermocouple_locations.csv": (
                    ["sensor_id", "x_mm", "y_mm", "z_mm"],
                    [["TC1", "", "", ""]],
                ),
                "thermal_camera.csv": (
                    ["time_s", "x_mm", "y_mm", "z_mm", "temperature_C"],
                    [],
                ),
                "fem_nodes.csv": (
                    ["node_id", "x_mm", "y_mm", "z_mm"],
                    [],
                ),
                "fem_temperatures.csv": (
                    ["time_s", "node_id", "temperature_C"],
                    [],
                ),
            }
            for name, (headers, data_rows) in csv_files.items():
                with (data_dir / name).open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    writer.writerows(data_rows)

            config = {
                "time_zero_s": 0.0,
                "thermocouple_time_column": "Time",
                "process": {
                    "power_kw": 2.0,
                    "travel_speed_m_s": 0.01,
                    "goldak_a_mm": 3.8,
                    "goldak_b_mm": 1.2,
                    "goldak_cf_mm": 6.0,
                    "goldak_cr_mm": 12.0,
                },
                "files": {
                    "thermocouples_csv": "data/thermocouples.csv",
                    "thermocouple_locations_csv": "data/thermocouple_locations.csv",
                    "thermal_camera_csv": "data/thermal_camera.csv",
                    "fem_nodes_csv": "data/fem_nodes.csv",
                    "fem_temperatures_csv": "data/fem_temperatures.csv",
                },
            }
            config_path = root / "validation_config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                "sensor 'TC1': blank coordinate\\(s\\) x_mm, y_mm, z_mm.*Training was not started",
            ):
                load_validation_data(config_path)

    def test_missing_or_header_only_sources_are_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            csv_headers = {
                "thermocouples.csv": ["Time", "TC1"],
                "thermocouple_locations.csv": ["sensor_id", "x_mm", "y_mm", "z_mm"],
                "fem_nodes.csv": ["node_id", "x_mm", "y_mm", "z_mm"],
                "fem_temperatures.csv": ["time_s", "node_id", "temperature_C"],
            }
            for name, headers in csv_headers.items():
                with (data_dir / name).open("w", newline="", encoding="utf-8") as file:
                    csv.writer(file).writerow(headers)

            config = {
                "time_zero_s": 0.0,
                "thermocouple_time_column": "Time",
                "process": {
                    "power_kw": 2.0,
                    "travel_speed_m_s": 0.01,
                    "goldak_a_mm": 3.8,
                    "goldak_b_mm": 1.2,
                    "goldak_cf_mm": 6.0,
                    "goldak_cr_mm": 12.0,
                },
                "files": {
                    "thermocouples_csv": "data/thermocouples.csv",
                    "thermocouple_locations_csv": "data/thermocouple_locations.csv",
                    "thermal_camera_csv": "data/thermal_camera.csv",
                    "fem_nodes_csv": "data/fem_nodes.csv",
                    "fem_temperatures_csv": "data/fem_temperatures.csv",
                },
            }
            config_path = root / "validation_config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

            data = load_validation_data(config_path)

            self.assertEqual(
                set(data["skipped_sources"]),
                {"thermocouples", "thermal_camera", "fem"},
            )
            self.assertEqual(data["thermocouples"], [])
            self.assertEqual(data["camera"], [])
            self.assertEqual(data["fem_count"], 0)

            model_dir = root / "network_test"
            model_dir.mkdir()
            torch.save(ConstantModel(), model_dir / "model_full.pkl")
            summary_path = run_validation(model_dir, data, root / "results")

            with summary_path.open("r", newline="", encoding="utf-8") as file:
                self.assertEqual(list(csv.DictReader(file)), [])
            self.assertFalse((root / "results" / "thermocouple_predictions.csv").exists())
            self.assertFalse((root / "results" / "thermal_camera_predictions.csv").exists())
            self.assertFalse((root / "results" / "fem_predictions.csv").exists())

    def test_fit_applies_separate_supervised_measurement_loss(self):
        class SimpleEquation:
            device = torch.device("cpu")

            def apply_bc(self, network, inputs, targets, predictions, actuals):
                predictions.append(network(inputs))
                actuals.append(targets)

            def apply_ic(self, network, inputs, targets, predictions, actuals):
                predictions.append(network(inputs))
                actuals.append(targets)

            def compute_res(self, network, inputs):
                return network(inputs).reshape(-1)

        class SimpleModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))
                self.lambda_residual = 1.0
                self.data_loss_weight = 1.0
                self.regularization_param = 0.0
                self.kernel_regularizer = 2
                self.num_epochs = 3
                self.optimizer = torch.optim.SGD(self.parameters(), lr=0.05)

            def forward(self, inputs):
                return self.scale * inputs[:, :1]

        points = torch.ones((1, 1))
        targets = torch.zeros((1, 1))
        training_data = type("TrainingData", (), {
            "data_coll": [(points, targets)],
            "data_boundary": [(points, targets)],
            "data_initial_internal": [(points, targets)],
            "data_measurements": [(points, torch.full_like(targets, 0.5))],
        })()
        history = []

        fit(
            SimpleEquation(),
            SimpleModel(),
            training_data,
            epoch_history=history,
        )

        self.assertTrue(all(row["data_loss"] > 0 for row in history))
        self.assertLess(history[-1]["data_loss"], history[0]["data_loss"])

    def test_thermocouple_split_is_per_sensor_and_deterministic(self):
        records = [
            ("T1", time_s, time_s / 5, 32.0, 0.0, -9.53, 20.0 + time_s)
            for time_s in range(6)
        ] + [
            ("T4", time_s, time_s / 5, 12.0, 10.0, -9.53, 25.0 + time_s)
            for time_s in range(6)
        ]

        training, held_out = _split_thermocouple_records(records, 3)

        self.assertEqual(len(training), 8)
        self.assertEqual(len(held_out), 4)
        self.assertEqual(
            {record[0] for record in held_out},
            {"T1", "T4"},
        )
        self.assertTrue(
            all(
                sum(record[0] == sensor for record in held_out) == 2
                for sensor in ("T1", "T4")
            )
        )

    def test_all_sources_run_and_write_temperature_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "data"
            data_dir.mkdir()
            rows = {
                "thermocouples.csv": (
                    ["Time", "TC1"],
                    [["0", "100"]],
                ),
                "thermocouple_locations.csv": (
                    ["sensor_id", "x_mm", "y_mm", "z_mm"],
                    [["TC1", "0", "0", "1"]],
                ),
                "thermal_camera.csv": (
                    ["time_s", "x_mm", "y_mm", "z_mm", "temperature_C"],
                    [["0", "0", "0", "1", "200"]],
                ),
                "fem_nodes.csv": (
                    ["node_id", "x_mm", "y_mm", "z_mm"],
                    [["N1", "0", "0", "0"], ["N2", "1", "0", "0"]],
                ),
                "fem_temperatures.csv": (
                    ["time_s", "node_id", "temperature_C"],
                    [["0", "N1", "300"], ["0", "N2", "400"]],
                ),
            }
            for name, (headers, data_rows) in rows.items():
                with (data_dir / name).open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(headers)
                    writer.writerows(data_rows)

            config = {
                "time_zero_s": 0.0,
                "thermocouple_time_column": "Time",
                "process": {
                    "power_kw": 2.0,
                    "travel_speed_m_s": 0.01,
                    "goldak_a_mm": 3.8,
                    "goldak_b_mm": 1.2,
                    "goldak_cf_mm": 6.0,
                    "goldak_cr_mm": 12.0,
                },
                "files": {
                    "thermocouples_csv": "data/thermocouples.csv",
                    "thermocouple_locations_csv": "data/thermocouple_locations.csv",
                    "thermal_camera_csv": "data/thermal_camera.csv",
                    "fem_nodes_csv": "data/fem_nodes.csv",
                    "fem_temperatures_csv": "data/fem_temperatures.csv",
                },
            }
            config_path = root / "validation_config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            model_dir = root / "network_test"
            model_dir.mkdir()
            torch.save(ConstantModel(), model_dir / "model_full.pkl")

            data = load_validation_data(config_path)
            summary_path = run_validation(model_dir, data, root / "results")

            with summary_path.open("r", newline="", encoding="utf-8") as file:
                summary_rows = list(csv.DictReader(file))
            self.assertEqual(len(summary_rows), 4)
            self.assertEqual({row["source"] for row in summary_rows}, {
                "thermocouple", "thermal_camera", "fem"
            })
            self.assertIn(
                "all camera samples",
                {row["measurement_id"] for row in summary_rows if row["source"] == "thermal_camera"},
            )
            self.assertEqual(
                (root / "results" / "fem_predictions.csv").is_file(), True
            )


if __name__ == "__main__":
    unittest.main()
