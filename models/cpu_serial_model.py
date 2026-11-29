import numpy as np

from .generic_model import GenericModel


class CPUSerialModel(GenericModel):
    """
    Single-threaded CPU solver using Velocity-Verlet integration.

    This is a direct port of the original Main.py logic.
    """

    EXPECTED_COMPLEXITY = "O(N^2)"

    def _run_solver(self) -> None:
        Pos = self.Pos
        Vel = self.Vel
        dt = self.dt
        N = self.n_bodies
        mG = self.mG
        r0 = self.r0

        def calc_dist(current_pos):
            dist = current_pos.reshape(2, N, 1) - current_pos.reshape(2, 1, N)
            r = np.sqrt(dist[0] ** 2 + dist[1] ** 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                norm_dist = dist / r
            return norm_dist, r

        def calc_acc(current_pos):
            norm_dist, r = calc_dist(current_pos)
            with np.errstate(divide="ignore", invalid="ignore"):
                acc = norm_dist * mG / (r ** 2)
            r_too_close = r < r0
            acc[:, r_too_close] = 0
            acc_summed = np.sum(acc, axis=1)
            return acc_summed

        def velocity_verlet(current_pos, current_vel, current_acc):
            predicted_pos = current_pos + current_vel * dt + 0.5 * current_acc * dt ** 2
            predicted_acc = calc_acc(predicted_pos)
            predicted_vel = current_vel + 0.5 * dt * (current_acc + predicted_acc)
            return predicted_pos, predicted_vel, predicted_acc

        current_acc = calc_acc(Pos[:, :, 0])
        for i in range(self.n_timesteps):
            Pos[:, :, i + 1], Vel[:, :, i + 1], current_acc = velocity_verlet(
                Pos[:, :, i], Vel[:, :, i], current_acc
            )



