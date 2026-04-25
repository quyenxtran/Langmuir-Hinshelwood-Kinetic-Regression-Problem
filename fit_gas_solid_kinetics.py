from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

R_GAS = 8.31446261815324  # J/mol/K
EXCLUDE_MEASUREMENTS = [18]


@dataclass(frozen=True)
class FitResult:
    name: str
    theta: np.ndarray
    cost: float
    success: bool
    message: str

    @property
    def params(self) -> dict[str, float]:
        k1, ea1, k2, ea2 = unpack_theta(self.theta)
        return {
            "k1": k1,
            "Ea1_J_per_mol": ea1,
            "Ea1_kJ_per_mol": ea1 / 1000.0,
            "k2": k2,
            "Ea2_J_per_mol": ea2,
            "Ea2_kJ_per_mol": ea2 / 1000.0,
        }


def load_data() -> pd.DataFrame:
    rows = [
        # measurement, A_Pa, C_Pa, mass_mg, T_C, dA_dt_mol_per_kg_hr
        (1, 50000, 0, 100, 0, -0.05757),
        (2, 50000, 0, 400, 0, -0.05702),
        (3, 50000, 0, 100, 200, -3.181),
        (4, 50000, 0, 400, 200, -3.057),
        (5, 50000, 0, 100, 400, -16.71),
        (6, 50000, 0, 400, 400, -14.89),
        (7, 50000, 20000, 100, 0, -0.05659),
        (8, 50000, 20000, 400, 0, -0.05602),
        (9, 50000, 20000, 100, 200, -2.763),
        (10, 50000, 20000, 400, 200, -2.620),
        (11, 50000, 20000, 100, 400, -12.17),
        (12, 50000, 20000, 400, 400, -11.42),
        (13, 80000, 0, 100, 0, -0.09233),
        (14, 80000, 0, 400, 0, -0.09147),
        (15, 80000, 0, 100, 200, -4.958),
        (16, 80000, 0, 400, 200, -4.706),
        (17, 80000, 0, 100, 400, -24.72),
        (18, 80000, 0, 400, 400, -21.55),
        (19, 80000, 20000, 100, 0, -0.08949),
        (20, 80000, 20000, 400, 0, -0.08927),
        (21, 80000, 20000, 100, 200, -4.320),
        (22, 80000, 20000, 400, 200, -4.052),
        (23, 80000, 20000, 100, 400, -18.87),
        (24, 80000, 20000, 400, 400, -16.72),
    ]
    df = pd.DataFrame(rows, columns=["measurement", "A_Pa", "C_Pa", "mass_mg", "T_C", "dA_dt"])
    df["T_K"] = df["T_C"] + 273.15
    df["rate_mag_obs"] = -df["dA_dt"]
    if (df["rate_mag_obs"] <= 0).any():
        raise ValueError("The fitting code expects all observed consumption-rate magnitudes to be positive.")
    return df


def unpack_theta(theta: np.ndarray) -> tuple[float, float, float, float]:
    """Map log-parameters to positive physical parameters: k1, Ea1, k2, Ea2."""
    k1, ea1, k2, ea2 = np.exp(theta)
    return float(k1), float(ea1), float(k2), float(ea2)


def rate_magnitude(theta: np.ndarray, A_pa: np.ndarray, C_pa: np.ndarray, T_k: np.ndarray) -> np.ndarray:
    """Positive rate magnitude r_A = -d[A]/dt in mol/kg/hr."""
    k1, ea1, k2, ea2 = unpack_theta(theta)
    numerator = k1 * A_pa * np.exp(-ea1 / (R_GAS * T_k))
    denominator = 1.0 + k2 * C_pa * np.exp(-ea2 / (R_GAS * T_k))
    return numerator / denominator


def model_dA_dt(theta: np.ndarray, A_pa: np.ndarray, C_pa: np.ndarray, T_k: np.ndarray) -> np.ndarray:
    """Signed model rate d[A]/dt, matching the negative sign convention in the table."""
    return -rate_magnitude(theta, A_pa, C_pa, T_k)


def residual_log(theta: np.ndarray, df_fit: pd.DataFrame) -> np.ndarray:
    """Log residuals give comparable weight to low- and high-temperature rates."""
    pred = rate_magnitude(
        theta,
        df_fit["A_Pa"].to_numpy(float),
        df_fit["C_Pa"].to_numpy(float),
        df_fit["T_K"].to_numpy(float),
    )
    obs = df_fit["rate_mag_obs"].to_numpy(float)
    return np.log(np.maximum(pred, 1e-300)) - np.log(np.maximum(obs, 1e-300))


def residual_linear(theta: np.ndarray, df_fit: pd.DataFrame) -> np.ndarray:
    """Linear residuals in signed d[A]/dt units. Useful as a sensitivity check."""
    pred = model_dA_dt(
        theta,
        df_fit["A_Pa"].to_numpy(float),
        df_fit["C_Pa"].to_numpy(float),
        df_fit["T_K"].to_numpy(float),
    )
    return pred - df_fit["dA_dt"].to_numpy(float)


def ordinary_least_squares(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit y = intercept + slope*x and return slope, intercept, and R^2."""
    slope, intercept = np.polyfit(x, y, deg=1)
    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": r_squared,
    }


def linearized_arrhenius_regression(df_fit: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compute transparent Arrhenius regressions used to estimate k1, Ea1, k2, and Ea2.

    For C = 0, the model reduces to ln(r/A) = ln(k1) - Ea1/R * (1/T).
    For paired C = 0 and C > 0 data at the same A and T,
    ln((r0/rC - 1)/C) = ln(k2) - Ea2/R * (1/T).
    """
    no_c = df_fit.loc[df_fit["C_Pa"] == 0].copy()
    if no_c.empty:
        raise ValueError("Need at least one C=0 row to regress k1 and Ea1.")

    arrhenius_df = no_c[
        ["measurement", "A_Pa", "C_Pa", "mass_mg", "T_C", "T_K", "rate_mag_obs"]
    ].copy()
    arrhenius_df["inv_T_K"] = 1.0 / arrhenius_df["T_K"]
    arrhenius_df["ln_rate_over_A"] = np.log(arrhenius_df["rate_mag_obs"] / arrhenius_df["A_Pa"])

    x1 = arrhenius_df["inv_T_K"].to_numpy(float)
    y1 = arrhenius_df["ln_rate_over_A"].to_numpy(float)
    reg1 = ordinary_least_squares(x1, y1)
    k1 = float(np.exp(reg1["intercept"]))
    ea1 = float(-reg1["slope"] * R_GAS)

    grouped = (
        df_fit.groupby(["A_Pa", "C_Pa", "T_C", "T_K"], as_index=False)
        .agg(rate_mag_mean=("rate_mag_obs", "mean"), n_measurements=("measurement", "count"))
    )

    inhibition_rows = []
    for (a_pa, t_c, t_k), group in grouped.groupby(["A_Pa", "T_C", "T_K"]):
        base = group.loc[group["C_Pa"] == 0]
        inhibited = group.loc[group["C_Pa"] > 0]
        if base.empty or inhibited.empty:
            continue

        rate_no_c = float(base.iloc[0]["rate_mag_mean"])
        for _, row in inhibited.iterrows():
            c_pa = float(row["C_Pa"])
            rate_with_c = float(row["rate_mag_mean"])
            inhibition_term = rate_no_c / rate_with_c - 1.0
            if inhibition_term <= 0:
                continue
            inhibition_rows.append(
                {
                    "A_Pa": float(a_pa),
                    "C_Pa": c_pa,
                    "T_C": float(t_c),
                    "T_K": float(t_k),
                    "inv_T_K": 1.0 / float(t_k),
                    "rate_no_C_mean": rate_no_c,
                    "rate_with_C_mean": rate_with_c,
                    "inhibition_term_r0_over_rC_minus_1": inhibition_term,
                    "ln_inhibition_over_C": float(np.log(inhibition_term / c_pa)),
                }
            )

    inhibition_df = pd.DataFrame(inhibition_rows)
    if inhibition_df.empty:
        raise ValueError("Need paired C=0 and C>0 rows at the same A and T to regress k2 and Ea2.")

    x2 = inhibition_df["inv_T_K"].to_numpy(float)
    y2 = inhibition_df["ln_inhibition_over_C"].to_numpy(float)
    reg2 = ordinary_least_squares(x2, y2)
    k2 = float(np.exp(reg2["intercept"]))
    ea2 = float(-reg2["slope"] * R_GAS)

    summary = {
        "linearized_k1": k1,
        "linearized_Ea1_J_per_mol": ea1,
        "linearized_Ea1_kJ_per_mol": ea1 / 1000.0,
        "linearized_k1_intercept_ln_k1": reg1["intercept"],
        "linearized_k1_slope_minus_Ea1_over_R": reg1["slope"],
        "linearized_k1_r_squared": reg1["r_squared"],
        "linearized_k2": k2,
        "linearized_Ea2_J_per_mol": ea2,
        "linearized_Ea2_kJ_per_mol": ea2 / 1000.0,
        "linearized_k2_intercept_ln_k2": reg2["intercept"],
        "linearized_k2_slope_minus_Ea2_over_R": reg2["slope"],
        "linearized_k2_r_squared": reg2["r_squared"],
    }
    return summary, arrhenius_df, inhibition_df


def initial_guesses(n_random: int = 5, seed: int = 7) -> list[np.ndarray]:
    """Generate log-parameter initial guesses for multi-start optimization."""
    rng = np.random.default_rng(seed)
    guesses = [
        np.log(np.array([1e-2, 2.0e4, 1e-4, 1.0e4])),
        np.log(np.array([1e-1, 3.0e4, 1e-5, 1.0e4])),
        np.log(np.array([1e-3, 1.5e4, 1e-4, 2.0e4])),
        np.log(np.array([1e0, 5.0e4, 1e-6, 2.0e4])),
    ]
    for _ in range(n_random):
        guesses.append(
            np.log(
                np.array(
                    [
                        10 ** rng.uniform(-5, 2),      # k1
                        10 ** rng.uniform(3, 5.2),     # Ea1, J/mol
                        10 ** rng.uniform(-10, -2),    # k2, 1/Pa
                        10 ** rng.uniform(2, 5.2),     # Ea2, J/mol
                    ]
                )
            )
        )
    return guesses


def fit_model(df_fit: pd.DataFrame, name: str, objective: str = "log", robust: bool = False) -> FitResult:
    """Fit kinetic parameters using nonlinear least squares."""
    if objective not in {"log", "linear"}:
        raise ValueError("objective must be 'log' or 'linear'")

    residual_fn = residual_log if objective == "log" else residual_linear
    loss = "soft_l1" if robust else "linear"

    lower = np.log(np.array([1e-8, 1.0, 1e-12, 1.0]))
    upper = np.log(np.array([1e3, 3e5, 1.0, 3e5]))

    best = None
    for guess in initial_guesses():
        result = least_squares(
            residual_fn,
            guess,
            args=(df_fit,),
            bounds=(lower, upper),
            loss=loss,
            max_nfev=2000,
        )
        if best is None or result.cost < best.cost:
            best = result

    assert best is not None
    return FitResult(
        name=name,
        theta=best.x,
        cost=float(best.cost),
        success=bool(best.success),
        message=str(best.message),
    )


def make_prediction_table(df: pd.DataFrame, fit: FitResult) -> pd.DataFrame:
    out = df.copy()
    out["pred_rate_mag"] = rate_magnitude(
        fit.theta,
        out["A_Pa"].to_numpy(float),
        out["C_Pa"].to_numpy(float),
        out["T_K"].to_numpy(float),
    )
    out["pred_dA_dt"] = -out["pred_rate_mag"]
    out["residual_dA_dt"] = out["dA_dt"] - out["pred_dA_dt"]
    out["abs_pct_error"] = 100.0 * np.abs(out["residual_dA_dt"] / out["dA_dt"])
    out["excluded_from_primary_fit"] = out["measurement"].isin(EXCLUDE_MEASUREMENTS)
    return out


def save_figure(fig: plt.Figure, output_stem: str) -> None:
    """Save each figure as a PNG for reports."""
    out_path = Path(f"{output_stem}.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    print(f"Saved figure to: {out_path.resolve()}")
    plt.close(fig)


def plot_linearized_regressions(
    arrhenius_df: pd.DataFrame,
    inhibition_df: pd.DataFrame,
    summary: dict[str, float],
    output_stem: str = "q2_linearized_regressions",
) -> None:
    """Plot the two straight-line regressions that estimate k1, Ea1, k2, and Ea2."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)

    ax = axes[0]
    for (a_pa, mass_mg), group in arrhenius_df.groupby(["A_Pa", "mass_mg"]):
        ax.scatter(
            group["inv_T_K"],
            group["ln_rate_over_A"],
            s=58,
            label=f"A={a_pa:.0f} Pa, mass={mass_mg:.0f} mg",
        )
    x_line = np.linspace(arrhenius_df["inv_T_K"].min(), arrhenius_df["inv_T_K"].max(), 100)
    y_line = (
        summary["linearized_k1_intercept_ln_k1"]
        + summary["linearized_k1_slope_minus_Ea1_over_R"] * x_line
    )
    ax.plot(x_line, y_line, color="black", linewidth=1.8, label="OLS fit")
    ax.set_title("Regress k1 and Ea1 from C = 0 data")
    ax.set_xlabel("1 / T (1/K)")
    ax.set_ylabel("ln(rA / [A])")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)
    ax.text(
        0.03,
        0.04,
        "\n".join(
            [
                f"k1 = {summary['linearized_k1']:.4g}",
                f"Ea1 = {summary['linearized_Ea1_kJ_per_mol']:.3g} kJ/mol",
                f"R^2 = {summary['linearized_k1_r_squared']:.5f}",
            ]
        ),
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db"},
    )

    ax = axes[1]
    for a_pa, group in inhibition_df.groupby("A_Pa"):
        ax.scatter(
            group["inv_T_K"],
            group["ln_inhibition_over_C"],
            s=64,
            label=f"A={a_pa:.0f} Pa",
        )
    x_line = np.linspace(inhibition_df["inv_T_K"].min(), inhibition_df["inv_T_K"].max(), 100)
    y_line = (
        summary["linearized_k2_intercept_ln_k2"]
        + summary["linearized_k2_slope_minus_Ea2_over_R"] * x_line
    )
    ax.plot(x_line, y_line, color="black", linewidth=1.8, label="OLS fit")
    ax.set_title("Regress k2 and Ea2 from product inhibition")
    ax.set_xlabel("1 / T (1/K)")
    ax.set_ylabel("ln((r0/rC - 1) / [C])")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)
    ax.text(
        0.03,
        0.04,
        "\n".join(
            [
                f"k2 = {summary['linearized_k2']:.4g}",
                f"Ea2 = {summary['linearized_Ea2_kJ_per_mol']:.3g} kJ/mol",
                f"R^2 = {summary['linearized_k2_r_squared']:.5f}",
            ]
        ),
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db"},
    )

    fig.suptitle("Linearized Arrhenius Regressions for Gas-Solid Kinetics", fontsize=15, fontweight="bold")
    save_figure(fig, output_stem)

    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    for (a_pa, mass_mg), group in arrhenius_df.groupby(["A_Pa", "mass_mg"]):
        ax.scatter(
            group["inv_T_K"],
            group["ln_rate_over_A"],
            s=64,
            label=f"A={a_pa:.0f} Pa, mass={mass_mg:.0f} mg",
        )
    x_line = np.linspace(arrhenius_df["inv_T_K"].min(), arrhenius_df["inv_T_K"].max(), 100)
    y_line = (
        summary["linearized_k1_intercept_ln_k1"]
        + summary["linearized_k1_slope_minus_Ea1_over_R"] * x_line
    )
    ax.plot(x_line, y_line, color="black", linewidth=1.8, label="OLS fit")
    ax.set_title("Regress k1 and Ea1 from C = 0 Data")
    ax.set_xlabel("1 / T (1/K)")
    ax.set_ylabel("ln(rA / [A])")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)
    ax.text(
        0.03,
        0.04,
        "\n".join(
            [
                f"k1 = {summary['linearized_k1']:.4g}",
                f"Ea1 = {summary['linearized_Ea1_kJ_per_mol']:.3g} kJ/mol",
                f"R^2 = {summary['linearized_k1_r_squared']:.5f}",
            ]
        ),
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db"},
    )
    save_figure(fig, "q2_regress_k1_ea1")

    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    for a_pa, group in inhibition_df.groupby("A_Pa"):
        ax.scatter(
            group["inv_T_K"],
            group["ln_inhibition_over_C"],
            s=68,
            label=f"A={a_pa:.0f} Pa",
        )
    x_line = np.linspace(inhibition_df["inv_T_K"].min(), inhibition_df["inv_T_K"].max(), 100)
    y_line = (
        summary["linearized_k2_intercept_ln_k2"]
        + summary["linearized_k2_slope_minus_Ea2_over_R"] * x_line
    )
    ax.plot(x_line, y_line, color="black", linewidth=1.8, label="OLS fit")
    ax.set_title("Regress k2 and Ea2 from Product Inhibition")
    ax.set_xlabel("1 / T (1/K)")
    ax.set_ylabel("ln((r0/rC - 1) / [C])")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)
    ax.text(
        0.03,
        0.04,
        "\n".join(
            [
                f"k2 = {summary['linearized_k2']:.4g}",
                f"Ea2 = {summary['linearized_Ea2_kJ_per_mol']:.3g} kJ/mol",
                f"R^2 = {summary['linearized_k2_r_squared']:.5f}",
            ]
        ),
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d1d5db"},
    )
    save_figure(fig, "q2_regress_k2_ea2")


def plot_fit_diagnostics(
    pred_table: pd.DataFrame,
    output_stem: str = "q2_nonlinear_fit_diagnostics",
) -> None:
    """Plot observed-vs-predicted rates, signed residuals, and absolute percent errors."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    color_by_t = {0: "#2563eb", 200: "#059669", 400: "#dc2626"}

    ax = axes[0]
    for t_c, group in pred_table.groupby("T_C"):
        included = group.loc[~group["excluded_from_primary_fit"]]
        ax.scatter(
            included["rate_mag_obs"],
            included["pred_rate_mag"],
            s=np.where(included["mass_mg"].eq(100), 45, 75),
            color=color_by_t.get(int(t_c), "#374151"),
            alpha=0.86,
            label=f"{t_c:.0f} C",
        )
    excluded = pred_table.loc[pred_table["excluded_from_primary_fit"]]
    if not excluded.empty:
        ax.scatter(
            excluded["rate_mag_obs"],
            excluded["pred_rate_mag"],
            s=105,
            marker="D",
            color="#f59e0b",
            edgecolor="black",
            linewidth=0.8,
            label="excluded #18",
        )
    min_rate = min(pred_table["rate_mag_obs"].min(), pred_table["pred_rate_mag"].min()) * 0.8
    max_rate = max(pred_table["rate_mag_obs"].max(), pred_table["pred_rate_mag"].max()) * 1.2
    ax.plot([min_rate, max_rate], [min_rate, max_rate], color="black", linestyle="--", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min_rate, max_rate)
    ax.set_ylim(min_rate, max_rate)
    ax.set_title("Observed vs predicted")
    ax.set_xlabel("Observed |d[A]/dt| (mol/kg/hr)")
    ax.set_ylabel("Predicted |d[A]/dt| (mol/kg/hr)")
    ax.grid(True, which="both", color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)

    ax = axes[1]
    colors = np.where(pred_table["excluded_from_primary_fit"], "#f59e0b", "#64748b")
    ax.bar(pred_table["measurement"], pred_table["residual_dA_dt"], color=colors)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("Signed residuals")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Observed - predicted d[A]/dt")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    ax = axes[2]
    ax.bar(pred_table["measurement"], pred_table["abs_pct_error"], color=colors)
    ax.set_title("Absolute percent error")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Absolute percent error (%)")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    fig.suptitle("Nonlinear Fit Diagnostics for Final Four-Parameter Model", fontsize=15, fontweight="bold")
    save_figure(fig, output_stem)

    fig, ax = plt.subplots(figsize=(6.6, 5.2), constrained_layout=True)
    for t_c, group in pred_table.groupby("T_C"):
        included = group.loc[~group["excluded_from_primary_fit"]]
        ax.scatter(
            included["rate_mag_obs"],
            included["pred_rate_mag"],
            s=np.where(included["mass_mg"].eq(100), 48, 78),
            color=color_by_t.get(int(t_c), "#374151"),
            alpha=0.86,
            label=f"{t_c:.0f} C",
        )
    if not excluded.empty:
        ax.scatter(
            excluded["rate_mag_obs"],
            excluded["pred_rate_mag"],
            s=110,
            marker="D",
            color="#f59e0b",
            edgecolor="black",
            linewidth=0.8,
            label="excluded #18",
        )
    ax.plot([min_rate, max_rate], [min_rate, max_rate], color="black", linestyle="--", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(min_rate, max_rate)
    ax.set_ylim(min_rate, max_rate)
    ax.set_title("Observed vs Predicted Rate Magnitude")
    ax.set_xlabel("Observed |d[A]/dt| (mol/kg/hr)")
    ax.set_ylabel("Predicted |d[A]/dt| (mol/kg/hr)")
    ax.grid(True, which="both", color="#e5e7eb", linewidth=0.8)
    ax.legend(fontsize=8)
    save_figure(fig, "q2_observed_vs_predicted")

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    ax.bar(pred_table["measurement"], pred_table["residual_dA_dt"], color=colors)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_title("Signed Residuals")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Observed - predicted d[A]/dt")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    save_figure(fig, "q2_signed_residuals")

    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    ax.bar(pred_table["measurement"], pred_table["abs_pct_error"], color=colors)
    ax.set_title("Absolute Percent Error")
    ax.set_xlabel("Measurement")
    ax.set_ylabel("Absolute percent error (%)")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    save_figure(fig, "q2_absolute_percent_error")


def paired_mass_diagnostic(df: pd.DataFrame) -> pd.DataFrame:
    """Compare 100 mg vs 400 mg measurements at identical A, C, and T."""
    rows = []
    for (a_pa, c_pa, t_c), group in df.groupby(["A_Pa", "C_Pa", "T_C"]):
        if {100, 400}.issubset(set(group["mass_mg"])):
            row_100 = group.loc[group["mass_mg"] == 100].iloc[0]
            row_400 = group.loc[group["mass_mg"] == 400].iloc[0]
            diff = abs(row_100["dA_dt"] - row_400["dA_dt"])
            rows.append(
                {
                    "A_Pa": a_pa,
                    "C_Pa": c_pa,
                    "T_C": t_c,
                    "measurement_100mg": int(row_100["measurement"]),
                    "measurement_400mg": int(row_400["measurement"]),
                    "dA_dt_100mg": float(row_100["dA_dt"]),
                    "dA_dt_400mg": float(row_400["dA_dt"]),
                    "abs_difference": float(diff),
                    "relative_difference_vs_100mg": float(diff / abs(row_100["dA_dt"])),
                }
            )
    return pd.DataFrame(rows).sort_values("abs_difference", ascending=False)


def print_fit_summary(fit: FitResult) -> None:
    print(f"\n=== {fit.name} ===")
    print(f"success: {fit.success}")
    print(f"cost: {fit.cost:.6g}")
    print(f"message: {fit.message}")
    for key, value in fit.params.items():
        print(f"{key}: {value:.8g}")


def print_linearized_summary(summary: dict[str, float]) -> None:
    print("\n=== Linearized Arrhenius regressions used to estimate constants ===")
    print("C = 0 regression: ln(r/A) = ln(k1) - Ea1/R * (1/T)")
    print(f"ln(k1) intercept: {summary['linearized_k1_intercept_ln_k1']:.8g}")
    print(f"slope -Ea1/R: {summary['linearized_k1_slope_minus_Ea1_over_R']:.8g}")
    print(f"k1: {summary['linearized_k1']:.8g}")
    print(f"Ea1_J_per_mol: {summary['linearized_Ea1_J_per_mol']:.8g}")
    print(f"Ea1_kJ_per_mol: {summary['linearized_Ea1_kJ_per_mol']:.8g}")
    print(f"R^2: {summary['linearized_k1_r_squared']:.8g}")

    print("\nPaired inhibition regression: ln((r0/rC - 1)/C) = ln(k2) - Ea2/R * (1/T)")
    print(f"ln(k2) intercept: {summary['linearized_k2_intercept_ln_k2']:.8g}")
    print(f"slope -Ea2/R: {summary['linearized_k2_slope_minus_Ea2_over_R']:.8g}")
    print(f"k2: {summary['linearized_k2']:.8g}")
    print(f"Ea2_J_per_mol: {summary['linearized_Ea2_J_per_mol']:.8g}")
    print(f"Ea2_kJ_per_mol: {summary['linearized_Ea2_kJ_per_mol']:.8g}")
    print(f"R^2: {summary['linearized_k2_r_squared']:.8g}")


def main() -> None:
    df = load_data()

    print("\nLargest 100 mg vs 400 mg same-condition discrepancies:")
    print(paired_mass_diagnostic(df).to_string(index=False))

    df_primary = df.loc[~df["measurement"].isin(EXCLUDE_MEASUREMENTS)].copy()

    linearized_summary, arrhenius_df, inhibition_df = linearized_arrhenius_regression(df_primary)
    print_linearized_summary(linearized_summary)

    out_linearized_json = Path("q2_linearized_params.json")
    out_linearized_json.write_text(json.dumps(linearized_summary, indent=2) + "\n", encoding="utf-8")
    out_arrhenius_csv = Path("q2_arrhenius_regression_points.csv")
    arrhenius_df.to_csv(out_arrhenius_csv, index=False)
    out_inhibition_csv = Path("q2_inhibition_regression_points.csv")
    inhibition_df.to_csv(out_inhibition_csv, index=False)
    print(f"\nSaved linearized parameter estimates to: {out_linearized_json.resolve()}")
    print(f"Saved Arrhenius regression points to: {out_arrhenius_csv.resolve()}")
    print(f"Saved product-inhibition regression points to: {out_inhibition_csv.resolve()}")
    plot_linearized_regressions(arrhenius_df, inhibition_df, linearized_summary)

    primary_fit = fit_model(df_primary, name="Primary fit: log residuals, excluding #18", objective="log")
    print_fit_summary(primary_fit)

    print_fit_summary(fit_model(df, name="Sensitivity: log residuals, all data", objective="log"))
    print_fit_summary(fit_model(df.loc[df["mass_mg"] == 100].copy(), name="Sensitivity: log residuals, 100 mg data only", objective="log"))
    print_fit_summary(fit_model(df_primary, name="Sensitivity: robust linear residuals, excluding #18", objective="linear", robust=True))

    pred_table = make_prediction_table(df, primary_fit)
    display_cols = [
        "measurement",
        "A_Pa",
        "C_Pa",
        "mass_mg",
        "T_C",
        "dA_dt",
        "pred_dA_dt",
        "residual_dA_dt",
        "abs_pct_error",
        "excluded_from_primary_fit",
    ]

    print("\nPredicted signed reaction rates from primary fit:")
    print(pred_table[display_cols].to_string(index=False, float_format=lambda x: f"{x:.6g}"))

    out_csv = Path("q2_fit_results.csv")
    pred_table[display_cols].to_csv(out_csv, index=False)
    print(f"\nSaved prediction table to: {out_csv.resolve()}")
    plot_fit_diagnostics(pred_table)

    out_params_json = Path("q2_fit_params.json")
    out_params_json.write_text(json.dumps(primary_fit.params, indent=2) + "\n", encoding="utf-8")
    print(f"Saved primary nonlinear-fit parameters to: {out_params_json.resolve()}")


if __name__ == "__main__":
    main()
