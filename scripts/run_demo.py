from src.spacecraft_nmpc.simulate import run_simulation
from src.spacecraft_nmpc.plotting import make_plots

if __name__ == "__main__":
    sim_data = run_simulation()
    metrics = make_plots(sim_data, "results")
    print(metrics)
