from ThermoPINNs import *#EquationBaseClass, SquareDomain, generator_points, DirichletBC, NeumannBC
from .BoundaryConditions import SurfaceHeatFluxBC
import numpy as np
import torch


class EquationClass(EquationBaseClass):
    def __init__(
        self,
        ambient_temperature_c=21.0,
        convection_coefficient_w_m2k=10.0,
        surface_emissivity=0.8,
        fixture_temperature_c=21.0,
        contact_conductance_w_m2k=1000.0,
    ):
        EquationBaseClass.__init__(self)
        boundary_parameters = (
            ambient_temperature_c,
            convection_coefficient_w_m2k,
            surface_emissivity,
            fixture_temperature_c,
            contact_conductance_w_m2k,
        )
        if not all(np.isfinite(value) for value in boundary_parameters):
            raise ValueError("Thermal boundary parameters must be finite.")
        if convection_coefficient_w_m2k < 0 or contact_conductance_w_m2k < 0:
            raise ValueError("Heat-transfer coefficients must be non-negative.")
        if not 0 <= surface_emissivity <= 1:
            raise ValueError("Surface emissivity must be between 0 and 1.")
        if ambient_temperature_c <= -273.15 or fixture_temperature_c <= -273.15:
            raise ValueError("Boundary temperatures must be above absolute zero.")

        self.ambient_temperature_c = ambient_temperature_c
        self.convection_coefficient_w_m2k = convection_coefficient_w_m2k
        self.surface_emissivity = surface_emissivity
        self.fixture_temperature_c = fixture_temperature_c
        self.contact_conductance_w_m2k = contact_conductance_w_m2k
        self.stefan_boltzmann_w_m2k4 = 5.670374419e-8

        self.type_of_points = "will be defined from outside"
        self.output_dimension = 1
        self.space_dimensions = 3
        self.time_dimensions = 1

        """ # define input parameters except for space and time dimensions
        self.parameter_dimensions = 8
        self.parameters_values = torch.tensor([[0.005, 0.02],  # conductivity/1000
                                               [0.002, 0.005],  # density in kg/mm3 *Cp
                                               [1.0, 5.0],  # arc power kW (stored in kW)
                                               [0.005, 0.020],  # travel speed m/s
                                               [0.08, 0.20],  # Goldak a: transverse bead width
                                               [0.08, 0.40],  # Goldak b: penetration/deposition depth
                                               [0.05, 0.25],  # Goldak cf: front length
                                               [0.10, 0.40]])  # Goldak cr: rear length """

        self.parameter_dimensions = 8
        self.parameters_values = torch.tensor([
            [0.025, 0.050],  # conductivity / 1000 (W/(mm*K)) for mild steel
            [0.0035, 0.0055],  # density * Cp (J/(mm^3*K)) for mild steel
            [1.5, 3.32],  # arc power in Watts (check if self.source multiplies by 1000!)
            [0.005, 0.0127],  # travel speed in m/s (5 to 15 mm/s)
            [3.5, 4.2],  # Goldak b (transverse half-width in mm; Table 3 = 3.8)
            [1.0, 1.5],  # Goldak c (penetration depth in mm; Table 3 = 1.2)
            [5.0, 7.0],  # Goldak af (front length in mm; Table 3 = 6.0)
            [11.0, 14.0],  # Goldak ar (rear length in mm; Table 3 = 12.0)
        ])
        
        self.extrema_values = torch.tensor([
            [-0.05, 1.0],  # normalized time t (t=1 is end of 64 mm track)
            [-18.8, 82.8],  # x in mm (101.6 mm plate centered on track x=0..64)
            [-50.8, 50.8],  # y in mm (101.6 mm plate, centered at y=0)
            [-9.53, 8.4],  # z in mm (9.53 mm substrate depth + 8.4 mm bead height)
        ])

        # t=1 corresponds to the torch completing the 64 mm deposition track.
        self.vm = 64.0
        self.substrate_top_z = 0.0
        self.track_start_x = 0.0
        self.track_end_x = self.track_start_x + self.vm
        self.bead_width = 6.0
        self.bead_height = 8.4
        self.deposition_surface_z = self.substrate_top_z + self.bead_height
        self.arc_center_z = self.substrate_top_z + 0.5 * self.bead_height
        self.activation_sample_count = 128
        self._bead_surface_samples = torch.quasirandom.SobolEngine(
            dimension=3, scramble=True, seed=128
        ).draw(self.activation_sample_count)
        self._substrate_surface_samples = torch.quasirandom.SobolEngine(
            dimension=3, scramble=True, seed=256
        ).draw(self.activation_sample_count)

        # Efficiency is process/arc dependent and may be identified by training.
        self.arc_efficiency = 0.85

        # the output temperature is normaliyed by umax
        self.umax = 3000
        self.list_of_BC = list([[self.ub1, self.ub1], [self.ub1, self.ub1], [self.ub1, self.ub1]])
        self.extrema_values = self.extrema_values if self.parameters_values is None else torch.cat(
            [self.extrema_values, self.parameters_values], 0)
        self.square_domain = SquareDomain(self.output_dimension,
                                          self.time_dimensions,
                                          self.space_dimensions,
                                          self.list_of_BC,
                                          self.extrema_values,
                                          self.type_of_points,
                                          vel_wave=self.a)
        self.setuparr = np.array([])
        self.a_type = "constant"

    def a(self):
        # for absorbing boundary conditions; did not use in our study
        return 1.0

    def add_collocation_points(self, n_coll, random_seed):
        self.square_domain.type_of_points = self.type_of_points # type_of_points will be defined in PINNS.py
        x_coll, y_coll = self.square_domain.add_collocation_points(n_coll, random_seed)
        if n_coll == 0:
            return x_coll, y_coll

        # Keep the configured sampler's process-parameter samples, while
        # reserving points for the narrow bead and moving heat-affected region.
        n_bead = n_coll // 3
        n_source = n_coll // 3
        random_values = torch.rand((n_coll, 4), dtype=x_coll.dtype, device=x_coll.device)
        time_min, time_max = self.extrema_values[0]

        if n_bead:
            bead_points = x_coll[:n_bead]
            bead_y = (random_values[:n_bead, 0] - 0.5) * self.bead_width
            normalized_y = 2 * bead_y / self.bead_width
            bead_top = self.substrate_top_z + self.bead_height * torch.sqrt(
                torch.clamp(1 - normalized_y ** 2, min=0)
            )
            bead_points[:, 0] = time_min + random_values[:n_bead, 1] * (time_max - time_min)
            bead_points[:, 1] = self.track_start_x + random_values[:n_bead, 2] * self.vm
            bead_points[:, 2] = bead_y
            bead_points[:, 3] = self.substrate_top_z + random_values[:n_bead, 3] * (
                bead_top - self.substrate_top_z
            )

        if n_source:
            source_points = x_coll[n_bead:n_bead + n_source]
            source_random = random_values[n_bead:n_bead + n_source]
            time = time_min + source_random[:, 0] * (time_max - time_min)
            max_width = self.parameters_values[4, 1].to(x_coll.device)
            max_depth = self.parameters_values[5, 1].to(x_coll.device)
            max_rear_length = self.parameters_values[7, 1].to(x_coll.device)
            source_points[:, 0] = time
            source_points[:, 1] = torch.clamp(
                self.track_start_x + time * self.vm +
                (source_random[:, 1] - 0.5) * 4 * max_rear_length,
                min=self.extrema_values[1, 0].item(),
                max=self.extrema_values[1, 1].item(),
            )
            source_points[:, 2] = (source_random[:, 2] - 0.5) * 6 * max_width
            source_points[:, 3] = self.substrate_top_z - 3 * max_depth + source_random[:, 3] * (
                self.bead_height + 3 * max_depth
            )

        permutation = torch.randperm(n_coll, device=x_coll.device)
        return x_coll[permutation], y_coll[permutation]

    def add_boundary_points(self, n_boundary, random_seed):
        return self.square_domain.add_boundary_points(n_boundary, random_seed)

    def add_initial_points(self, n_initial, random_seed):
        extrema_0 = self.extrema_values[:, 0]  # minimum values
        extrema_f = self.extrema_values[:, 1]  # maximum values
        x_time_0 = generator_points(n_initial, self.time_dimensions + self.space_dimensions + self.parameter_dimensions,
                                    random_seed, "initial_center", True)
        x_time_0[:, 0] = torch.full(size=(n_initial,), fill_value=0.0)
        x_time_0 = x_time_0 * (extrema_f - extrema_0) + extrema_0
        x_time_0[:, 3] = self.extrema_values[3, 0] + torch.rand(
            n_initial, dtype=x_time_0.dtype, device=x_time_0.device
        ) * (self.substrate_top_z - self.extrema_values[3, 0])

        y_time_0 = self.u0(x_time_0)

        return x_time_0, y_time_0

    def apply_bc(self, model, x_b_train, u_b_train, u_pred_var_list, u_train_var_list):
        self.square_domain.apply_boundary_conditions(
            model,
            x_b_train,
            u_b_train,
            u_pred_var_list,
            u_train_var_list,
            boundary_mask=self._material_boundary_mask,
        )
        for residual in (
            self._free_surface_residual(model, x_b_train),
            self._substrate_top_surface_residual(model, x_b_train),
        ):
            if residual.numel():
                u_pred_var_list.append(residual)
                u_train_var_list.append(torch.zeros_like(residual))

    def _material_boundary_mask(self, points, space_dimension, boundary):
        if space_dimension == 2 and boundary == 1:
            return torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
        return self.material_active_mask(points)

    def apply_ic(self, model, x_u_train, u_train, u_pred_var_list, u_train_var_list):
        for j in range(self.output_dimension):
            if x_u_train.shape[0] != 0:
                u = model(x_u_train)[:, j]
                u_pred_var_list.append(u)
                u_train_var_list.append(u_train[:])

    def compute_res(self, network, x_f_train):
        '''
        Compute the residual of PDEs
        :param network: NN model
        :param x_f_train: input of collocation points
        :return: residual of PDEs
        '''
        self.network = network
        x_f_train.requires_grad = True
        u = network(x_f_train)[:, 0].reshape(-1, )
        grad_u = torch.autograd.grad(u, x_f_train, grad_outputs=torch.ones_like(u).to(self.device), create_graph=True)[
            0]
        grad_u_t = grad_u[:, 0]
        grad_u_x = grad_u[:, 1]
        grad_u_y = grad_u[:, 2]
        grad_u_z = grad_u[:, 3]

        rhocp = self.heat_capacity_density(u)
        c = self.conductivity(u)
        grad_u_xx = torch.autograd.grad(c * grad_u_x, x_f_train, grad_outputs=torch.ones_like(u).to(self.device),
                                        create_graph=True)[0][:, 1]
        grad_u_yy = torch.autograd.grad(c * grad_u_y, x_f_train, grad_outputs=torch.ones_like(u).to(self.device),
                                        create_graph=True)[0][:, 2]
        grad_u_zz = torch.autograd.grad(c * grad_u_z, x_f_train, grad_outputs=torch.ones_like(u).to(self.device),
                                        create_graph=True)[0][:, 3]
        # Speed is stored in m/s.  Convert it to mm/s for the normalized-time scale.
        travel_speed_mm_s = x_f_train[:, 7] * 1000
        time = self.vm / travel_speed_mm_s
        heat_source = self.source(x_f_train) * time / (rhocp * self.umax)
        res2 = (grad_u_xx.reshape(-1, ) + grad_u_yy.reshape(-1, ) + grad_u_zz.reshape(-1, )) * time / (rhocp)
        pde_residual = grad_u_t.reshape(-1, ) - res2 - heat_source

        # enforce temperatures above 0
        value = 25
        mask_temp = torch.le(u * self.umax, value)
        pde_residual[mask_temp] = (
            abs(u[mask_temp] * self.umax - value) *
            torch.sign(pde_residual[mask_temp]) +
            pde_residual[mask_temp]
        )

        material_active = self.material_active_mask(x_f_train)
        substrate_points = x_f_train[:, 3] <= self.substrate_top_z
        before_track = x_f_train[:, 0] <= 0
        pde_residual = torch.where(
            substrate_points & before_track,
            grad_u_t.reshape(-1, ),
            pde_residual,
        )
        residual = pde_residual[material_active]

        activation_residual = self._activation_temperature_residual(network, x_f_train)
        return torch.cat((residual, activation_residual))

    def bead_surface_height(self, y):
        normalized_y = 2 * (y - 0.0) / self.bead_width
        profile = torch.sqrt(torch.clamp(1 - normalized_y ** 2, min=0))
        return self.substrate_top_z + self.bead_height * profile

    def bead_region_mask(self, x):
        y = x[:, 2]
        z = x[:, 3]
        surface_z = self.bead_surface_height(y)
        return (
            (x[:, 1] >= self.track_start_x) &
            (x[:, 1] <= self.track_end_x) &
            (torch.abs(y) <= self.bead_width / 2) &
            (z > self.substrate_top_z) &
            (z <= surface_z)
        )

    def material_active_mask(self, x):
        substrate = x[:, 3] <= self.substrate_top_z
        bead = self.bead_region_mask(x)
        torch_position = self.track_start_x + x[:, 0] * self.vm
        deposited_bead = bead & (x[:, 1] < torch_position)
        return substrate | deposited_bead

    def _activation_temperature_residual(self, network, x_f_train):
        sample_count = min(x_f_train.shape[0], self.activation_sample_count)
        if sample_count == 0:
            return x_f_train.new_empty((0,))

        points = x_f_train[:sample_count].detach().clone()
        random_values = torch.rand(
            (sample_count, 3), dtype=points.dtype, device=points.device
        )
        bead_x = self.track_start_x + random_values[:, 0] * self.vm
        bead_y = (random_values[:, 1] - 0.5) * self.bead_width
        bead_surface = self.bead_surface_height(bead_y)
        bead_z = self.substrate_top_z + random_values[:, 2] * (
            bead_surface - self.substrate_top_z
        )
        points[:, 0] = (bead_x - self.track_start_x) / self.vm
        points[:, 1] = bead_x
        points[:, 2] = bead_y
        points[:, 3] = bead_z

        substrate_points = points.clone()
        substrate_points[:, 3] = self.substrate_top_z
        bead_temperature = network(points)[:, 0]
        substrate_temperature = network(substrate_points)[:, 0]
        return bead_temperature - substrate_temperature

    def _thermal_boundary_residual(self, network, points, normal_components, contact=False):
        points = points.detach().clone().requires_grad_(True)
        normalized_temperature = network(points)[:, 0]
        temperature_gradient = torch.autograd.grad(
            normalized_temperature,
            points,
            grad_outputs=torch.ones_like(normalized_temperature),
            create_graph=True,
        )[0]
        normal_gradient = torch.zeros_like(normalized_temperature)
        for axis, normal_component in normal_components.items():
            normal_gradient = normal_gradient + temperature_gradient[:, axis] * normal_component

        temperature_c = normalized_temperature * self.umax
        if contact:
            outward_heat_flux_w_mm2 = (
                self.contact_conductance_w_m2k
                * (temperature_c - self.fixture_temperature_c)
                / 1e6
            )
        else:
            surface_temperature_k = (temperature_c + 273.15).clamp_min(1.0)
            ambient_temperature_k = self.ambient_temperature_c + 273.15
            outward_heat_flux_w_mm2 = (
                self.convection_coefficient_w_m2k
                * (temperature_c - self.ambient_temperature_c)
                + self.surface_emissivity
                * self.stefan_boltzmann_w_m2k4
                * (surface_temperature_k.pow(4) - ambient_temperature_k**4)
            ) / 1e6

        conductivity_w_mm_k = self.conductivity(normalized_temperature).clamp_min(1e-8)
        return normal_gradient + outward_heat_flux_w_mm2 / (
            conductivity_w_mm_k * self.umax
        )

    def _planar_heat_flux_residual(self, network, points, space_dimension, boundary):
        axis = space_dimension + 1
        normal_sign = -1.0 if boundary == 0 else 1.0
        normal = points.new_full((points.shape[0],), normal_sign)
        contact = space_dimension == 1 and boundary == 0
        return self._thermal_boundary_residual(
            network, points, {axis: normal}, contact=contact
        )

    def _free_surface_residual(self, network, reference_points):
        sample_count = min(reference_points.shape[0], self.activation_sample_count)
        if sample_count == 0:
            return reference_points.new_empty((0,))

        samples = self._bead_surface_samples[:sample_count].to(
            device=reference_points.device, dtype=reference_points.dtype
        )
        points = reference_points[:sample_count].detach().clone()
        points[:, 1] = self.track_start_x + samples[:, 0] * self.vm
        points[:, 2] = (samples[:, 1] - 0.5) * self.bead_width
        points[:, 3] = self.bead_surface_height(points[:, 2])
        activation_time = (points[:, 1] - self.track_start_x) / self.vm
        time_max = self.extrema_values[0, 1].item()
        points[:, 0] = activation_time + samples[:, 2] * (time_max - activation_time)

        normal_y = 8 * points[:, 2] / (self.bead_width ** 2)
        relative_z = points[:, 3] - self.substrate_top_z
        normal_z = 2 * relative_z / (self.bead_height ** 2)
        normal_length = torch.sqrt(normal_y.square() + normal_z.square()).clamp_min(1e-8)
        return self._thermal_boundary_residual(
            network,
            points,
            {2: normal_y / normal_length, 3: normal_z / normal_length},
        )

    def _substrate_top_surface_residual(self, network, reference_points):
        sample_count = min(reference_points.shape[0], self.activation_sample_count)
        if sample_count == 0:
            return reference_points.new_empty((0,))

        samples = self._substrate_surface_samples[:sample_count].to(
            device=reference_points.device, dtype=reference_points.dtype
        )
        points = reference_points[:sample_count].detach().clone()
        time_min, time_max = self.extrema_values[0, 0].item(), self.extrema_values[0, 1].item()
        x_min, x_max = self.extrema_values[1, 0].item(), self.extrema_values[1, 1].item()
        y_min, y_max = self.extrema_values[2, 0].item(), self.extrema_values[2, 1].item()
        points[:, 0] = time_min + samples[:, 2] * (time_max - time_min)
        points[:, 1] = x_min + samples[:, 0] * (x_max - x_min)
        points[:, 2] = y_min + samples[:, 1] * (y_max - y_min)
        points[:, 3] = self.substrate_top_z

        torch_position = self.track_start_x + self.vm * points[:, 0]
        on_deposited_bead = (
            (points[:, 1] >= self.track_start_x)
            & (points[:, 1] <= self.track_end_x)
            & (points[:, 1] <= torch_position)
            & (points[:, 2].abs() <= self.bead_width / 2)
        )
        points = points[~on_deposited_bead]
        if points.shape[0] == 0:
            return reference_points.new_empty((0,))
        return self._thermal_boundary_residual(
            network,
            points,
            {3: points.new_ones(points.shape[0])},
        )

    def v0(self, x):
        return torch.zeros((x.shape[0], 1))

    def ub0(self, t):
        type_BC = [DirichletBC()]
        u0 = 25 / self.umax
        u = torch.full(size=(t.shape[0], 1), fill_value=u0)
        return u, type_BC

    def ub1(self, t):
        '''
        Define boundary conditions
        :param t:
        :return:
        '''
        type_BC = [SurfaceHeatFluxBC(self)]
        u = torch.full(size=(t.shape[0], 1), fill_value=0.0)
        return u, type_BC

    def ub2(self, t):
        type_BC = [NeumannBC()]
        u = torch.full(size=(t.shape[0], 1), fill_value=0.0)
        return u, type_BC

    def u0(self, x):
        '''
        Assign 25 as the initial temperature for the whole domain (one can define their own initial condition)
        :param t: inputs of the collocation point for initial condition
        :return: output at these collocation point for initial condition
        '''
        self.ini = 25 / self.umax
        u0 = torch.ones(x.shape[0]) * self.ini
        return u0

    def conductivity(self, u):
        u = u * self.umax
        # c = 0.0000193533 * u + 0.0092405
        c = (0234.887443886408 + 0.018367198 * u + 225.10088 * torch.tanh(0.0118783 * (u - 1543.815))) / 1000
        return c

    def heat_capacity_density(self, u):
        u = u * self.umax
        # rhocp = 0.00000141051 * u + 0.00374571
        rhocp = 8351.910158e-09 * (446.337248 + 0.14180844 * u - 61.431671211432 * torch.exp(
            -0.00031858431233904 * (u - 525) ** 2) + 1054.9650568 * torch.exp(-0.00006287810196136 * (u - 1545) ** 2))
        return rhocp


    def source(self, x):
        '''
        Define a moving double-ellipsoid Goldak heat source for WAAM.
        The same double-ellipsoid model is used for LPBF, but its width,
        depth, and power parameters are calibrated for the WAAM process.
        :param x: inputs of collocation points
        :return: heat input
        '''
        arc_power_w = x[:, 6] * 1000

        x_phys = x[:, 1]
        y_phys = x[:, 2]
        z_phys = x[:, 3]

        a = x[:, 8]  # goldak width
        b = x[:, 9]  # goldak depth
        cf = x[:, 10]  # goldak front length
        cr = x[:, 11]  # goldak rear length

        ff = 2. / (1. + cr / cf)  # ratio of front part
        fr = 2. / (1. + cf / cr)  # ratio of rail part
        timestep = x[:, 0] * self.vm

        argfact = 1000

        c = cf * (torch.full(arc_power_w.size(), 0.5).to(self.device) + 0.5 * torch.tanh(argfact * (x_phys - timestep)).to(
            self.device)) + \
            cr * (torch.full(arc_power_w.size(), 0.5).to(self.device) + 0.5 * torch.tanh(argfact * (timestep - x_phys)).to(
            self.device))
        f = ff * (torch.full(arc_power_w.size(), 0.5).to(self.device) + 0.5 * torch.tanh(argfact * (x_phys - timestep)).to(
            self.device)) + \
            fr * (torch.full(arc_power_w.size(), 0.5).to(self.device) + 0.5 * torch.tanh(argfact * (timestep - x_phys)).to(
            self.device))
        c.to(self.device)
        f.to(self.device)

        mask = 1 - 1. / (
                    1 + torch.exp((x[:, 0] - 0.03) * 400))  # have a logistic function as ramp in the beginning at t=0
        heat = (2 * f * self.arc_efficiency * arc_power_w / (a * b * c) *
                (np.sqrt(3 / np.pi)) ** 3 * torch.exp(
                    -3 * ((x_phys - timestep) ** 2 / c ** 2 +
                          y_phys ** 2 / a ** 2 +
                          (z_phys - self.arc_center_z) ** 2 / b ** 2)) * mask)

        return heat