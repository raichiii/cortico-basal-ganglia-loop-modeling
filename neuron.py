import numpy as np
import matplotlib.pyplot as plt


class A1:
    id_ = 0


class A2:
    id_ = 1


class S1:
    id_ = 2


class S2:
    id_ = 3


def plot_activity(M, input_val, input_to, t_pre=4, t_silence=2, t_post=40):
    M_silence = M.copy()
    M_silence[[A1.id_, A2.id_]] = 0
    M_silence[:, [A1.id_, A2.id_]] = 0
    X = np.array([0, 0, 0, 0], dtype="f")
    t_all = t_pre + t_silence + t_post
    res_ctrl = []
    for i in range(t_all):
        res_ctrl.append(X.copy())
        X = update_val(X, M, input_val, input_to)

    res_ctrl = np.array(res_ctrl)

    X = np.array([0, 0, 0, 0], dtype="f")
    res = [X.copy()]
    for i in range(t_pre):
        X[...] = update_val(X, M, input_val, input_to)
        res.append(X.copy())
    for i in range(t_silence):
        X[...] = update_val(X, M_silence, input_val, input_to)
        res.append(X.copy())
    for i in range(t_post):
        X[...] = update_val(X, M, input_val, input_to)
        res.append(X.copy())

    res = np.array(res)

    for neuron in [A1, A2, S1, S2]:
        fig, ax = plt.subplots()
        ax.text(0.02, 0.98, neuron.__name__, va="top", transform=ax.transAxes)
        ax.plot(res_ctrl[:, neuron.id_])
        ax.plot(res[:, neuron.id_])


def update_val(X, M, input_val, input_to):
    X[input_to] += input_val
    X[...] = M @ X
    return X
