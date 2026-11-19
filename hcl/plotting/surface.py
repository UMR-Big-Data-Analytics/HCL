import os

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa

from hcl.definitions import ROOT_DIR
from hcl.plotting.consts import (
    save_figure,
    setup_publication_style,
)

# Shared panel geometry so that both surface figures use heatmaps of identical size.
PANEL_IN = 1.03
PANEL_GAP_IN = 0.15
TITLE_IN = 0.22
XLABEL_IN = 0.4
COLORBAR_GAP_IN = 0.12
COLORBAR_WIDTH_IN = 0.1
COLORBAR_LABEL_IN = 0.55


def _square_panel_grid(rows: int, cols: int, *, ylabel_in: float):
    """Create a ``rows`` x ``cols`` grid of square panels of ``PANEL_IN`` inches with a colorbar on the right.

    The layout is given in absolute inches (instead of being derived from the figure width) so that
    figures with a different number of panels still share the same panel and font sizes and can be
    included in LaTeX at their natural size.
    """
    width = ylabel_in + cols * PANEL_IN + (cols - 1) * PANEL_GAP_IN + COLORBAR_GAP_IN + COLORBAR_WIDTH_IN
    width += COLORBAR_LABEL_IN
    height = TITLE_IN + rows * PANEL_IN + (rows - 1) * PANEL_GAP_IN + XLABEL_IN
    fig = plt.figure(figsize=(width, height))

    axes = np.empty((rows, cols), dtype=object)
    for i in range(rows):
        for j in range(cols):
            left = ylabel_in + j * (PANEL_IN + PANEL_GAP_IN)
            bottom = XLABEL_IN + (rows - 1 - i) * (PANEL_IN + PANEL_GAP_IN)
            axes[i, j] = fig.add_axes(
                (left / width, bottom / height, PANEL_IN / width, PANEL_IN / height),
                sharex=axes[0, 0] if (i, j) != (0, 0) else None,
                sharey=axes[0, 0] if (i, j) != (0, 0) else None,
            )
            axes[i, j].tick_params(labelbottom=i == rows - 1, labelleft=j == 0)

    grid_height = rows * PANEL_IN + (rows - 1) * PANEL_GAP_IN
    cax_left = ylabel_in + cols * PANEL_IN + (cols - 1) * PANEL_GAP_IN + COLORBAR_GAP_IN
    cax = fig.add_axes((cax_left / width, XLABEL_IN / height, COLORBAR_WIDTH_IN / width, grid_height / height))
    return fig, axes, cax


def main():
    setup_publication_style()
    os.makedirs(ROOT_DIR / "results" / "plots", exist_ok=True)

    def lr(N_X: int, R_X: float, N_Y: int, R_Y: float, theta: float, gamma: float) -> float:
        cos_theta = np.cos(np.deg2rad(theta))
        N_XY = N_X + N_Y
        R_XY = np.sqrt(R_X**2 + R_Y**2 + 2 * R_X * R_Y * cos_theta)

        term_XY = N_XY * np.log(1 - R_XY / N_XY + gamma)
        term_X = N_X * np.log(1 - R_X / N_X + gamma)
        term_Y = N_Y * np.log(1 - R_Y / N_Y + gamma)

        return term_XY - term_X - term_Y

    # Fixed properties for A and C
    N_A, R_A = 10, 8.0  # R_bar = 0.8
    N_C, R_C = 10, 8.0  # R_bar = 0.8
    N_B = 10

    gammas = [0.001, 0.01, 0.1, 1]
    R_bars_B = [0.5, 0.8, 0.95]

    theta_AB_vals = np.linspace(0.0, 180.0, 100)
    theta_AC_vals = np.linspace(0.0, 180.0, 100)
    X, Y = np.meshgrid(theta_AB_vals, theta_AC_vals)

    fig, axes, cax = _square_panel_grid(len(R_bars_B), len(gammas), ylabel_in=0.62)

    for i, R_bar_B in enumerate(R_bars_B):
        R_B = N_B * R_bar_B
        for j, gamma in enumerate(gammas):
            Z = np.zeros_like(X)
            for r in range(X.shape[0]):
                for c in range(X.shape[1]):
                    cost_AB = lr(N_A, R_A, N_B, R_B, X[r, c], gamma)
                    cost_AC = lr(N_A, R_A, N_C, R_C, Y[r, c], gamma)
                    Z[r, c] = cost_AB - cost_AC

            ax = axes[i, j]
            # Normalize cmap nicely. We care about the sign.
            vmax = np.max(np.abs(Z))
            if vmax == 0:
                vmax = 1  # avoid division by zero

            # Plot heatmap
            im = ax.pcolormesh(
                X,
                Y,
                Z,
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                shading="nearest",
                antialiased=False,
                rasterized=True,
            )
            # Add a contour at 0
            ax.contour(X, Y, Z, levels=[0], colors="k", linestyles="--")

            if i == 0:
                ax.set_title(f"$\\gamma = {gamma}$")
            if j == 0:
                ax.set_ylabel(f"$\\bar{{R}}_B = {R_bar_B}$\n$\\theta_{{AC}}$")
            if i == len(R_bars_B) - 1:
                ax.set_xlabel("$\\theta_{AB}$")
            ax.set_xticks([0, 90, 180])
            ax.set_yticks([0, 45, 90, 135, 180])
            ax.set_box_aspect(1)

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("$\\Delta$", rotation=0, labelpad=8)
    save_figure(fig, ROOT_DIR / "results" / "plots" / "LR_surface_N_B_10.pdf")
    plt.close(fig)

    # Fixed properties for A and C
    N_A, R_A = 10, 8.0  # R_bar = 0.8
    N_C, R_C = 10, 8.0  # R_bar = 0.8

    N_Bs = [5, 10, 15]
    gamma = 0.01

    R_bars_B = [0.8]

    theta_AB_vals = np.linspace(0.0, 180.0, 100)
    theta_AC_vals = np.linspace(0.0, 180.0, 100)
    X, Y = np.meshgrid(theta_AB_vals, theta_AC_vals)

    fig, axes, cax = _square_panel_grid(len(R_bars_B), len(N_Bs), ylabel_in=0.62)

    for i, R_bar_B in enumerate(R_bars_B):
        for j, N_B in enumerate(N_Bs):
            R_B = N_B * R_bar_B
            Z = np.zeros_like(X)
            for r in range(X.shape[0]):
                for c in range(X.shape[1]):
                    cost_AB = lr(N_A, R_A, N_B, R_B, X[r, c], gamma)
                    cost_AC = lr(N_A, R_A, N_C, R_C, Y[r, c], gamma)
                    Z[r, c] = cost_AB - cost_AC

            ax = axes[i, j]
            # Normalize cmap nicely. We care about the sign.
            vmax = np.max(np.abs(Z))
            if vmax == 0:
                vmax = 1  # avoid division by zero

            # Plot heatmap
            im = ax.pcolormesh(
                X,
                Y,
                Z,
                cmap="RdBu",
                vmin=-vmax,
                vmax=vmax,
                shading="nearest",
                antialiased=False,
                rasterized=True,
            )
            # Add a contour at 0
            ax.contour(X, Y, Z, levels=[0], colors="k", linestyles="--")

            if i == 0:
                ax.set_title(f"$N_B = {N_B}$")
            if j == 0:
                ax.set_ylabel(f"$\\bar{{R}}_B = {R_bar_B}$\n$\\theta_{{AC}}$")
            ax.set_xlabel("$\\theta_{AB}$")
            ax.set_xticks([0, 90, 180])
            ax.set_yticks([0, 45, 90, 135, 180])
            ax.set_box_aspect(1)

    # A single row of panels: the constant parameters go into the supertitle and the shared
    # x label is drawn once under the middle panel instead of below every panel.
    # fig.suptitle(f"$\\bar{{R}}_B = {R_bars_B[0]}$, $\\gamma = {gamma}$")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("$\\Delta$", rotation=0, labelpad=8)
    save_figure(fig, ROOT_DIR / "results" / "plots" / "LR_surface_N_B_vary.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
