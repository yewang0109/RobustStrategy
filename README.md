# RobustStrategy

DESCRIPTION
-----------

Code for paper "Robust reactive strategies for iterated games on graphs".

The code is provided for theoretical calculations (written in Matlab R2024a) and numerical simulations (written in Python 3.10).

A Python version for the theoretical calculations (written in Python 3.10) is included in the theoretical_calculation_Python folder.

FILE
-----------

--Main_category_size_5: determine the category of all connected graphs of size five. Running this code produces the category outputs shown in Fig. 2A and B.

--Main_regular_fixation_probability_simulation: simulate the fixation probability of a mutant $ALLD^{\epsilon}$ taking over a population of $ALLC^{\epsilon}$ in regular graphs. This code allows for the simulation of the fixation probability of a reactive strategy invading another by adjusting the parameters $f$, $g$, $p$, and $q$. It can also be applied to other population structures, such as star and fan graphs.

--Main_star_transition_probability: calculate the transition probability matrix among the four corner strategies ($ALLC^{\epsilon}$, $TFT^{\epsilon}$, $ALLD^{\epsilon}$, and $ATFT^{\epsilon}$) in a star graph.

--Main_fan_transition_probability: calculate the transition probability matrix among the four corner strategies ($ALLC^{\epsilon}$, $TFT^{\epsilon}$, $ALLD^{\epsilon}$, and $ATFT^{\epsilon}$) in a fan graph.

--f_calculation_tau: function to calculate the values of $\tau_1$, $\tau_2$, and $\tau_3$ for a given network.

--f_network_category: function to determine the category of a given network.

The remaining files are subfunctions or data files needed to run the above scripts.

The theoretical_calculation_Python folder contains the following Python scripts, corresponding one-to-one with the main MATLAB scripts:

--Main_category_size_5_py: Python version of Main_category_size_5.

--Main_star_transition_probability_py: Python version of Main_star_transition_probability.

--Main_fan_transition_probability_py: Python version of Main_fan_transition_probability.

All subfunctions are integrated in network_calc.py. The data files (n_5.mat and n_5_coords.mat) are used for running Main_category_size_5_py.

The model_extensions folder contains the following files for memory-one robustness calculations and simulations under recurrent mutation:

--theory: calculate memory-one payoffs, network coefficients, and robustness intervals.

--simulate: main entry point for running the three simulation models.

--simulate_reactive36: simulate competition among 36 reactive strategies.

--simulate_memory_one16: simulate competition among 16 memory-one corner strategies.

--simulate_pairwise: simulate pairwise competition between $ALLC^{\epsilon}$ and each of the other 35 reactive strategies.

--paper_config.json: parameter grids, run lengths, and the number of independent trajectories per condition.

The empirical_networks folder contains the MATLAB code and data download instructions for Extended Data Fig. 1. The original network matrices for Fig. 6 are in `figure6_networks.mat`.

The required Python packages are listed in requirements.txt in the repository root.

NOTE
-----------
To run the code, keep all files in their original folders.

The scripts can be used directly or with parameter values or calculations adjusted as needed for each figure to reproduce the results reported in the paper.
