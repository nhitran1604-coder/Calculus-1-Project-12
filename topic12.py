"""
Topic 12: Parametric temperature-humidity trajectory and arc length.

Input CSV columns:
    time  : time in hours
    T1    : temperature in degrees Celsius
    RH_1  : relative humidity in percent

Dependencies:
    pip install pandas numpy matplotlib

Usage:
    python topic12.py file.csv
    python topic12.py file1.csv file2.csv
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Fixed normalization scales from the assignment (do not change between days).
T_REFERENCE = 20.0
T_SCALE = 5.0
RH_REFERENCE = 50.0
RH_SCALE = 10.0
COARSE_INTERVAL_HOURS = 0.5  # 30 minutes

pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.max_columns', None)

def load_csv(csv_path):
    """Read and store one day's data."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    columns = ["time", "T1", "RH_1"]

    # Convert values to numbers; invalid entries become NaN and are removed.
    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=columns)

    # Sort chronologically.
    df = df.sort_values("time")

    if len(df) < 2:
        raise ValueError(f"{csv_path.name}: at least two valid records are required.")

    if df["time"].duplicated().any():
        raise ValueError(f"{csv_path.name}: timestamps must be unique.")

    time = df["time"].to_numpy(dtype=float)

    intervals = np.diff(time)
    median_interval = float(np.median(intervals))

    print(f"\nData check: {csv_path.name}")
    print(f"  Valid records: {len(df)}")
    print(f"  Time range: {time[0]:.3f} to {time[-1]:.3f} hours")
    print(f"  Median sampling interval: {median_interval:.4f} hours "
          f"({median_interval * 60:.1f} minutes)")

    return df.reset_index(drop=True)


def add_normalized_coordinates(df):
    """Apply the assignment's dimensionless normalization."""
    result = df.copy()
    result["x"] = (result["T1"] - T_REFERENCE) / T_SCALE
    result["y"] = (result["RH_1"] - RH_REFERENCE) / RH_SCALE
    return result


def calculate_arc_length(df):
    """
    Calculate polygonal arc length and segment velocities.

    Linear interpolation is assumed between consecutive observations.
    The velocity components are constant within each individual segment.
    """
    time = df["time"].to_numpy(dtype=float)
    x = df["x"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)

    dt = np.diff(time)
    dx = np.diff(x)
    dy = np.diff(y)

    vx = dx / dt
    vy = dy / dt
    speed = np.sqrt(vx**2 + vy**2)

    segment_length = np.sqrt(dx**2 + dy**2)
    cumulative_length = np.concatenate(([0.0], np.cumsum(segment_length)))

    output = df.copy()
    output["cumulative_length"] = cumulative_length

    # Segment quantities are associated with the interval starting at row i.
    output["segment_vx"] = np.append(vx, np.nan)
    output["segment_vy"] = np.append(vy, np.nan)
    output["segment_speed"] = np.append(speed, np.nan)
    output["segment_length"] = np.append(segment_length, np.nan)

    total_length = float(cumulative_length[-1])
    return output, total_length


def calculate_coarse_length(df):
    """
    Linearly interpolate normalized coordinates onto a 30-minute grid,
    then calculate the polygonal length of that coarser trajectory.
    """
    original_time = df["time"].to_numpy(dtype=float)
    original_x = df["x"].to_numpy(dtype=float)
    original_y = df["y"].to_numpy(dtype=float)

    start = original_time[0]
    end = original_time[-1]

    coarse_time = np.arange(
        start, end + 1e-10, COARSE_INTERVAL_HOURS
    )

    if len(coarse_time) < 2:
        return np.nan, None

    coarse_x = np.interp(coarse_time, original_time, original_x)
    coarse_y = np.interp(coarse_time, original_time, original_y)

    coarse_length = float(
        np.sum(np.sqrt(np.diff(coarse_x)**2 + np.diff(coarse_y)**2))
    )

    coarse_df = pd.DataFrame({
        "time": coarse_time,
        "x": coarse_x,
        "y": coarse_y
    })

    return coarse_length, coarse_df


def save_plots(df, label, output_dir, coarse_df=None):
    """Save temperature, humidity, and parametric trajectory plots."""
    time = df["time"].to_numpy()
    x = df["x"].to_numpy()
    y = df["y"].to_numpy()

    # Plot 1: Temperature and relative humidity versus time.
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(time, df["T1"], marker=".", linewidth=1.2)
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title(f"{label}: Temperature and Relative Humidity")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time, df["RH_1"], marker=".", linewidth=1.2)
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("Relative humidity (%)")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / f"{label}_time_series.png", dpi=300)
    plt.close(fig)

    # Plot 2: Parametric trajectory, with arrows indicating time direction.
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(x, y, marker="o", markersize=3, linewidth=1.2,
            label="Original trajectory")

    # Draw direction arrows along the curve.
    if len(x) > 1:
        ax.quiver(
            x[:-1], y[:-1],
            np.diff(x), np.diff(y),
            angles="xy", scale_units="xy", scale=1,
            width=0.003, alpha=0.65
        )

    ax.scatter(x[0], y[0], marker="s", s=70, label="Start")
    ax.scatter(x[-1], y[-1], marker="X", s=80, label="End")

    if coarse_df is not None and len(coarse_df) > 1:
        ax.plot(
            coarse_df["x"], coarse_df["y"],
            marker="s", linestyle="--", markersize=4,
            label="Coarse trajectory"
        )

    ax.set_xlabel("Normalized temperature x(t)")
    ax.set_ylabel("Normalized relative humidity y(t)")
    ax.set_title(f"{label}: Parametric Temperature-Humidity Trajectory")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{label}_trajectory.png", dpi=300)
    plt.close(fig)

    # Plot 3: Cumulative arc length versus time.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(time, df["cumulative_length"], linewidth=1.5)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Cumulative normalized arc length")
    ax.set_title(f"{label}: Accumulated Arc Length")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"{label}_cumulative_length.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Topic 12 temperature-humidity CSV data."
    )
    parser.add_argument(
        "csv_files",
        nargs="+",
        help="One or two CSV files. Each file should represent one day."
    )
    args = parser.parse_args()

    if len(args.csv_files) > 2:
        parser.error("Please provide one or two CSV files (one file per day).")

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    summary_rows = []
    processed_days = []

    for day_number, csv_path in enumerate(args.csv_files, start=1):
        label = f"day{day_number}"

        df = load_csv(csv_path)
        df = add_normalized_coordinates(df)

        processed_df, original_length = calculate_arc_length(df)
        coarse_length, coarse_df = calculate_coarse_length(df)

        processed_df.to_csv(
            output_dir / f"{label}_processed_data.csv", index=False
        )

        save_plots(processed_df, label, output_dir, coarse_df)

        difference = coarse_length - original_length
        percent_difference = 100 * difference / original_length

        summary_rows.append({
            "day": label,
            "source_file": Path(csv_path).name,
            "number_of_records": len(processed_df),
            "start_time": processed_df["time"].iloc[0],
            "end_time": processed_df["time"].iloc[-1],
            "arc_length_normal": original_length,
            "arc_length_coarse": coarse_length,
            "length_difference": difference,
            "percentage_difference": percent_difference
        })

        processed_days.append((label, processed_df, original_length))

        print(f"\nResults for {label} ({Path(csv_path).name})")
        print(f"  Arc length at original sampling: {original_length:.6f}")
        if np.isfinite(coarse_length):
            print(f"  Arc length at 30-minute sampling: {coarse_length:.6f}")
            print(f"  Difference (30 min - original): {difference:.6f}")
        else:
            print("  Not enough data to calculate a 30-minute trajectory.")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "arc_length_summary.csv", index=False)

    # If two days are provided, compare them using exactly the same scales.
    if len(processed_days) == 2:
        fig, ax = plt.subplots(figsize=(8, 7))

        for label, df, length in processed_days:
            ax.plot(
                df["x"], df["y"],
                marker=".", markersize=3,
                linewidth=1.2,
                label=f"{label} (L = {length:.3f})"
            )

        ax.set_xlabel("Normalized temperature x(t)")
        ax.set_ylabel("Normalized relative humidity y(t)")
        ax.set_title("Comparison of Two Temperature-Humidity Trajectories")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "two_day_comparison.png", dpi=300)
        plt.close(fig)

    # Print summary
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nAll results have been saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
