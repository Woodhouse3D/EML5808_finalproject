import torch
import numpy as np


class CustomLoss(torch.nn.Module):
    '''
    Compute total loss for training PINNs
    '''
    def __init__(self):
        super(CustomLoss, self).__init__()

    def forward(
        self, Ec, network, x_u_train, u_train, x_b_train, u_b_train, x_f_train,
        training_set_class, x_measurements=None, u_measurements=None,
    ):
        lambda_residual = network.lambda_residual
        data_loss_weight = getattr(network, "data_loss_weight", 0.0)
        lambda_reg = network.regularization_param
        order_regularizer = network.kernel_regularizer

        u_pred_bound_list = list()
        u_train_bound_list = list()
        u_pred_ini_list = list()
        u_train_ini_list = list()

        if x_b_train.shape[0] != 0:
            Ec.apply_bc(network, x_b_train, u_b_train, u_pred_bound_list, u_train_bound_list)
        if x_u_train.shape[0] != 0:
            Ec.apply_ic(network, x_u_train, u_train, u_pred_ini_list, u_train_ini_list)

        u_pred_bound_vars = torch.cat(u_pred_bound_list, 0).to(Ec.device)
        u_train_bound_vars = torch.cat(u_train_bound_list, 0).to(Ec.device)
        u_pred_ini_vars = torch.cat(u_pred_ini_list, 0).to(Ec.device)
        u_train_ini_vars = torch.cat(u_train_ini_list, 0).to(Ec.device)

        assert not torch.isnan(u_pred_bound_vars).any()
        assert not torch.isnan(u_pred_ini_vars).any()

        loss_bound = (torch.mean(abs(u_pred_bound_vars - u_train_bound_vars) ** 2))
        loss_ini = (torch.mean(abs(u_pred_ini_vars - u_train_ini_vars) ** 2))

        res = Ec.compute_res(network, x_f_train).to(Ec.device)

        loss_res  =(torch.mean(abs(res) ** 2 ))#+abs(res) ** 4))
        loss_vars = loss_ini+loss_bound
        loss_reg  = regularization(network, order_regularizer)
        if x_measurements is None:
            loss_data = loss_vars.new_zeros(())
        else:
            measured_temperature = network(x_measurements)[:, 0]
            loss_data = torch.mean((measured_temperature - u_measurements[:, 0]) ** 2)

        #loss_v = torch.log10(lambda_residual*loss_vars + 2 * loss_res + lambda_reg * loss_reg)
        loss_v = (
            lambda_residual * loss_vars
            + data_loss_weight * loss_data
            + 2 * loss_res
            + lambda_reg * loss_reg
        )
        print(
            "Total Loss:", loss_v.detach().cpu().numpy().round(6),
            "| Boundary Loss:", torch.log10(loss_bound).detach().cpu().numpy().round(4),
            "| Initial Loss:", torch.log10(loss_ini).detach().cpu().numpy().round(4),
            "| Data MSE:", loss_data.detach().cpu().numpy().round(6),
            "| PDE Loss:", torch.log10(loss_res).detach().cpu().numpy().round(6),
            "\n",
        )

        return loss_v, loss_vars, loss_res, loss_data


def _record_epoch_history(history, epoch, batch_losses):
    if history is None or not batch_losses:
        return
    mean_losses = np.mean(batch_losses, axis=0)
    history.append({
        "epoch": epoch,
        "total_loss": float(mean_losses[0]),
        "initial_boundary_loss": float(mean_losses[1]),
        "pde_loss": float(mean_losses[2]),
        "data_loss": float(mean_losses[3]) if len(mean_losses) > 3 else 0.0,
    })


def fit(Ec, model, training_set_class, verbose=False, epoch_history=None):
    num_epochs = model.num_epochs
    optimizer = model.optimizer

    train_losses = list([np.nan, np.nan, np.nan, np.nan])
    freq = 50

    training_coll = training_set_class.data_coll
    training_boundary = training_set_class.data_boundary
    training_initial_internal = training_set_class.data_initial_internal
    training_measurements = getattr(training_set_class, "data_measurements", None)

    model.train()
    for epoch in range(num_epochs):
        epoch_losses = []
        if verbose and epoch % freq == 0:
            print("################################ ", epoch, " ################################")

        if len(training_boundary) != 0 and len(training_initial_internal) != 0:
            if training_measurements is None:
                measurement_batches = [(None, None)] * len(training_coll)
            else:
                measurement_batches = training_measurements

            for step, (
                (x_coll_train_, u_coll_train_),
                (x_b_train_, u_b_train_),
                (x_u_train_, u_train_),
                (x_measurements_train_, u_measurements_train_),
            ) in enumerate(zip(
                training_coll,
                training_boundary,
                training_initial_internal,
                measurement_batches,
            )):
                if verbose and epoch % freq == 0:
                    print("Batch Number:", step)

                x_coll_train_ = x_coll_train_.to(Ec.device)
                x_b_train_ = x_b_train_.to(Ec.device)
                u_b_train_ = u_b_train_.to(Ec.device)
                x_u_train_ = x_u_train_.to(Ec.device)
                u_train_ = u_train_.to(Ec.device)
                if x_measurements_train_ is not None:
                    x_measurements_train_ = x_measurements_train_.to(Ec.device)
                    u_measurements_train_ = u_measurements_train_.to(Ec.device)

                def closure():
                    optimizer.zero_grad()
                    loss_f, loss_vars, loss_pde, loss_data = CustomLoss().forward(
                        Ec,
                        model,
                        x_u_train_,
                        u_train_,
                        x_b_train_,
                        u_b_train_,
                        x_coll_train_,
                        training_set_class,
                        x_measurements_train_,
                        u_measurements_train_,
                    )
                    loss_f.backward()
                    train_losses[0] = loss_f
                    train_losses[1] = loss_vars
                    train_losses[2] = loss_pde
                    train_losses[3] = loss_data
                    return loss_f

                optimizer.step(closure=closure)
                epoch_losses.append([
                    float(loss.detach().cpu().item())
                    for loss in train_losses
                ])

                if torch.cuda.is_available():
                    del x_coll_train_
                    del x_b_train_
                    del u_b_train_
                    del x_u_train_
                    del u_train_
                    torch.cuda.empty_cache()
        _record_epoch_history(epoch_history, epoch + 1, epoch_losses)
    return train_losses

def regularization(model, p):
    reg_loss = 0
    for name, param in model.named_parameters():
        if 'weight' in name:
            reg_loss = reg_loss + torch.norm(param, p)
    return reg_loss


class StandardLoss(torch.nn.Module):
    def __init__(self):
        super(StandardLoss, self).__init__()

    def forward(self, Ec, network, x_u_train, u_train):
        loss_reg = regularization(network, 2)
        lambda_reg = network.regularization_param
        u_pred = network(x_u_train)
        loss = torch.log10(torch.mean((u_train[:, 0] - u_pred[:, 0]) ** 2) + lambda_reg * loss_reg)
        del u_train, u_pred
        print(loss)
        return loss


def StandardFit(Ec, model, training_set_class, verbose=False, epoch_history=None):
    num_epochs = model.num_epochs
    optimizer = model.optimizer

    train_losses = list([np.nan, np.nan, np.nan])
    freq = 4

    model.train()
    training_initial_internal = training_set_class.data_initial_internal
    for epoch in range(num_epochs):
        epoch_losses = []
        if verbose and epoch % freq == 0:
            print("################################ ", epoch, " ################################")

        for step, (x_u_train_, u_train_) in enumerate(training_initial_internal):
            if verbose and epoch % freq == 0:
                print("Batch Number:", step)

            if torch.cuda.is_available():
                x_u_train_ = x_u_train_.cuda()
                u_train_ = u_train_.cuda()

            def closure():
                optimizer.zero_grad()
                loss_f = StandardLoss().forward(Ec, model, x_u_train_, u_train_)
                loss_f.backward()
                train_losses[0] = loss_f
                train_losses[1] = torch.tensor(0.)
                train_losses[2] = torch.tensor(0.)
                return loss_f
            print(step)
            optimizer.step(closure=closure)
            epoch_losses.append([
                float(loss.detach().cpu().item())
                for loss in train_losses
            ])

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            del x_u_train_
            del u_train_
        _record_epoch_history(epoch_history, epoch + 1, epoch_losses)

    return train_losses
