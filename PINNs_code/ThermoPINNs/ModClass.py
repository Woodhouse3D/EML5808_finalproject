import torch
import torch.nn as nn
import math

pi = math.pi


class Swish(nn.Module):
    def __init__(self, ):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


class Sin(nn.Module):
    def __init__(self, ):
        super().__init__()

    def forward(self, x):
        return torch.sin(x)


def activation(name):
    if name in ['tanh', 'Tanh']:
        return nn.Tanh()
    elif name in ['relu', 'ReLU']:
        return nn.ReLU(inplace=True)
    elif name in ['lrelu', 'LReLU']:
        return nn.LeakyReLU(inplace=True)
    elif name in ['sigmoid', 'Sigmoid']:
        return nn.Sigmoid()
    elif name in ['softplus', 'Softplus']:
        return nn.Softplus(beta=4)
    elif name in ['celu', 'CeLU']:
        return nn.CELU()
    elif name in ['swish']:
        return Swish()
    elif name in ['sin']:
        return Sin()
    else:
        raise ValueError('Unknown activation function')


class Pinns(nn.Module):

    def __init__(self, input_dimension, output_dimension, network_properties, input_extrema):
        super(Pinns, self).__init__()
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        input_extrema = torch.as_tensor(input_extrema, dtype=torch.float32)
        if input_extrema.shape != (input_dimension, 2):
            raise ValueError(
                "Input extrema must have shape ({}, 2); got {}".format(
                    input_dimension, tuple(input_extrema.shape)
                )
            )
        if not torch.isfinite(input_extrema).all():
            raise ValueError("Input extrema must contain only finite values")
        if torch.any(input_extrema[:, 1] <= input_extrema[:, 0]):
            raise ValueError("Every input maximum must be greater than its minimum")
        self.register_buffer("input_min", input_extrema[:, 0].clone())
        self.register_buffer("input_max", input_extrema[:, 1].clone())
        self.n_hidden_layers = int(network_properties["hidden_layers"])
        self.neurons = int(network_properties["neurons"])
        self.lambda_residual = float(network_properties["residual_parameter"])
        self.data_loss_weight = float(network_properties.get("data_loss_weight", 0.0))
        if not math.isfinite(self.data_loss_weight) or self.data_loss_weight < 0:
            raise ValueError("data_loss_weight must be finite and non-negative")
        self.kernel_regularizer = int(network_properties["kernel_regularizer"])
        self.regularization_param = float(network_properties["regularization_parameter"])
        self.num_epochs = int(network_properties["epochs"])
        self.act_string = str(network_properties["activation"])
        self.optimizer = network_properties["optimizer"]

        self.input_layer = nn.Linear(self.input_dimension, self.neurons)

        self.hidden_layers = nn.ModuleList(
            [nn.Linear(self.neurons, self.neurons) for _ in range(self.n_hidden_layers - 1)])
        self.output_layer = nn.Linear(self.neurons, self.output_dimension)

        self.activation = activation(self.act_string)

    def normalize_inputs(self, x):
        return 2.0 * (x - self.input_min) / (self.input_max - self.input_min) - 1.0

    def forward(self, x):
        x = self.normalize_inputs(x)
        x = self.activation(self.input_layer(x))
        for k, l in enumerate(self.hidden_layers):
            x = self.activation(l(x))
        return self.output_layer(x)


def init_xavier(model):
    def init_weights(m):
        if type(m) == nn.Linear and m.weight.requires_grad and m.bias.requires_grad:
            # gain = nn.init.calculate_gain('tanh')
            gain = 1
            torch.nn.init.xavier_uniform_(m.weight, gain=gain)
            torch.nn.init.uniform_(m.bias, 0, 1)

            # torch.nn.init.xavier_uniform_(m.bias)
            # m.bias.data.fill_(0)

    model.apply(init_weights)
