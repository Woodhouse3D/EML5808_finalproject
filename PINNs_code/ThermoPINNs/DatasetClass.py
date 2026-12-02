import torch
import torch.utils
import torch.utils.data
from torch.utils.data import DataLoader
import os


class DefineDataset:
    def __init__(
        self, Ec, n_collocation, n_boundary, n_initial, n_internal, batches,
        random_seed, shuffle=False, measurement_data=None,
    ):
        self.Ec = Ec
        self.n_collocation = n_collocation
        self.n_boundary = n_boundary
        self.n_initial = n_initial
        self.n_internal = n_internal
        self.batches = batches
        self.random_seed = random_seed
        self.shuffle = shuffle

        self.space_dimensions = self.Ec.space_dimensions
        self.time_dimensions = self.Ec.time_dimensions
        self.input_dimensions = self.Ec.space_dimensions + self.Ec.time_dimensions
        self.output_dimension = self.Ec.output_dimension
        self.BC = None
        self.data_coll = None
        self.data_boundary = None
        self.data_initial_internal = None
        self.measurement_data = measurement_data
        if measurement_data is None:
            self.n_measurements = 0
        else:
            if len(measurement_data) != 2:
                raise ValueError("measurement_data must contain inputs and temperature targets")
            inputs, temperatures = measurement_data
            if inputs.ndim != 2 or temperatures.ndim != 2:
                raise ValueError("measurement inputs and targets must be rank-two tensors")
            if inputs.shape[0] != temperatures.shape[0]:
                raise ValueError("measurement inputs and targets must have matching row counts")
            self.n_measurements = inputs.shape[0]
        self.n_samples = (
            self.n_collocation
            + 2 * self.n_boundary * self.space_dimensions
            + self.n_initial * self.time_dimensions
            + self.n_internal
            + self.n_measurements
        )

        if self.batches == "full":
            self.batches = int(self.n_samples)
        else:
            self.batches = int(self.batches)

    def assemble_dataset(self, safe=True):

        fraction_coll = int(self.batches * self.n_collocation / self.n_samples)
        fraction_boundary = int(self.batches * 2 * self.n_boundary * self.space_dimensions / self.n_samples)
        fraction_initial = int(self.batches * self.n_initial / self.n_samples)
        fraction_internal = int(self.batches * self.n_internal / self.n_samples)
        fraction_measurements = int(self.batches * self.n_measurements / self.n_samples)

        x_coll, y_coll = self.Ec.add_collocation_points(self.n_collocation, self.random_seed)
        x_b, y_b = self.Ec.add_boundary_points(self.n_boundary, self.random_seed)

        x_time_internal, y_time_internal = self.Ec.add_initial_points(self.n_initial, self.random_seed)

        if self.n_internal != 0:
            x_internal, y_internal = self.Ec.add_internal_points(self.n_internal, self.random_seed)
            print(y_time_internal, y_internal)
            x_time_internal = torch.cat([x_time_internal, x_internal], 0)
            y_time_internal = torch.cat([y_time_internal, y_internal], 0)

        print("###################################")
        print("collocation: ", x_coll[1:10,:], x_coll.shape, y_coll.shape)
        print(' collocation_max: ', torch.max(x_coll,0)[0], '\n', 'collocation_min: ', torch.min(x_coll,0)[0])
        print("internal: ",x_time_internal[1:10,:], x_time_internal.shape, y_time_internal.shape)
        print(' internal_max: ', torch.max(x_time_internal,0)[0], '\n', 'internal_min: ', torch.min(x_time_internal,0)[0])
        print("boundary: ",x_b[1:10,:], x_b.shape, y_b.shape)
        print(' boundary_max: ', torch.max(x_b,0)[0], '\n', 'boundary_min: ', torch.min(x_b,0)[0])
        print("###################################")


        if self.n_collocation == 0:
            self.data_coll = DataLoader(torch.utils.data.TensorDataset(x_coll, y_coll), batch_size=1, shuffle=False)
        else:
            self.data_coll = DataLoader(torch.utils.data.TensorDataset(x_coll, y_coll), batch_size=fraction_coll, shuffle=self.shuffle)

        if self.n_boundary == 0:
            self.data_boundary = DataLoader(torch.utils.data.TensorDataset(x_b, y_b), batch_size=1, shuffle=False)
        else:
            self.data_boundary = DataLoader(torch.utils.data.TensorDataset(x_b, y_b), batch_size=fraction_boundary, shuffle=self.shuffle)

        if fraction_internal == 0 and fraction_initial == 0:
            self.data_initial_internal = DataLoader(torch.utils.data.TensorDataset(x_time_internal, y_time_internal), batch_size=1, shuffle=False)
        else:
            self.data_initial_internal = DataLoader(torch.utils.data.TensorDataset(x_time_internal, y_time_internal), batch_size=fraction_initial + fraction_internal,
                                                    shuffle=self.shuffle)

        self.data_measurements = None
        if self.measurement_data is not None and self.n_measurements:
            x_measurements, y_measurements = self.measurement_data
            self.data_measurements = DataLoader(
                torch.utils.data.TensorDataset(x_measurements, y_measurements),
                batch_size=max(1, fraction_measurements),
                shuffle=self.shuffle,
            )

        if safe:
            folder = 'Points'
            if(not os.path.exists(folder)):
                os.mkdir(folder)

            torch.save(x_coll, "%s/x_coll_%s.pt" % (folder, folder))
            torch.save(y_coll, "%s/y_coll_%s.pt" % (folder, folder))

            torch.save(x_b, "%s/x_b_%s.pt" % (folder, folder))
            torch.save(y_b, "%s/y_b_%s.pt" % (folder, folder))

            torch.save(x_time_internal, "%s/x_time_internal_%s.pt" % (folder, folder))
            torch.save(y_time_internal, "%s/y_time_internal_%s.pt" % (folder, folder))
            print('Safed points dataset')
