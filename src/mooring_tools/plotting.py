""" Plotting functions for CTD and DOSTA data  """
# plotting.py

import matplotlib.pyplot as plt

# This creates a module with the plotting functions plot_raw_timeseries and plot_burst_stats
# (see first_analysis_edited.ipynb) notebook

def plot_raw_timeseries(ctd, dosta, t1=None, t2=None):    
    """Plot raw (unresampled) CTD temperature/salinity and DOSTA oxygen."""    

    # Subset the data based on the window to look at    
    window = slice(t1, t2)    
    ctd_w = ctd.sel(time=window)    
    dosta_w = dosta.sel(time=window)    

    # Plot the first subplot    
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)    
    ax.plot(ctd_w["time"], ctd_w["sea_water_temperature"], color="tab:red", linestyle="", marker=".", label="Temperature (°C)")    
    ax.set_ylabel("Temperature (°C)", color="tab:red")    ax.set_title("Irminger Sea Temperature and Salinity at 12m Depth")    

    # Create a second y-axis on the first subplot    
    ax2 = ax.twinx()    
    ax2.plot(ctd_w["time"], ctd_w["sea_water_practical_salinity"], color="tab:blue", linestyle="", marker=".", label="Salinity (PSU)")    
    ax2.set_ylabel("Salinity (PSU)", color="tab:blue")    
    ax.grid()    
    ax2.grid()   

    # Plot the second subplot    
    axb.plot(dosta_w["time"], dosta_w["oxygen_concentration_corrected"], color="tab:green", linestyle="", marker=".", label="Oxygen (µmol/kg)")    
    axb.set_ylabel("Oxygen (µmol/kg)", color="tab:green")    
    axb.grid()    

    fig.autofmt_xdate()    
    return fig
    
def plot_burst_stats(raw, stats, var, label, color, t1=None, t2=None):    
    """Plot raw points against burst-median +/- 2*MAD for one variable."""    

    # Subset the data based on the window to look at    
    window = slice(t1, t2)    
    raw_w = raw.sel(time=window)    
    median = stats[var]["median"].loc[window]    
    mad = stats[var]["mad"].loc[window]    
    
    # Plot the subsetted data    
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))    
    ax.plot(raw_w["time"], raw_w[var], color=color, linestyle="", marker=".", alpha=0.4, label="Raw")    
    ax.plot(median.index, median, color=color, label="Burst median")    
    ax.fill_between(median.index, median - 2 * mad, median + 2 * mad, color=color, alpha=0.3, linewidth=0, label="±2 MAD")    
    ax.set_ylabel(label)    
    ax.set_title(f"{label}: burst median ± 2 MAD")    
    ax.legend()    
    ax.grid()    
    fig.autofmt_xdate()    
    
    return fig