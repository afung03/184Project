# CS1840 Final Project

### Alex Fung, Joe Hulsizer, and Maria Priebe Rocha

This repository contains all files for our final project, which uses multi-agent PPO in a competitive setting to simulate a presidential election under various voter generation frameworks.

`CS1840_Project_Final_Report.pdf` contains our paper summarizing the project.

`US_election.py` contains data common to all instances of the program, specifically an array containing the names, electoral vote counts, and voting age population for each of the 51 districts.

`election_env.py` contains the election environment using a Gym wrapper. Aditionally, this file includes definitions for the State and Voter classes used to store state representations and voter objects. It also includes definitions for functions implementing each voter generation framework, namely normal, single issue, and polarized.

`ppo_algo.py` houses the multi-agent PPO algorithm we programmed. This includes the ActorCritic and CentralizedCritic networks, as well as the Memory class used to store trajectories.

`normal_mvt.py` holds the training loop and visualization functions for the normal voter scenario MVT vs. learner candidate experiment. `polarized_mvt.py` and `singleissue_mvt.py` hold the same content for their respective voter scenarios.

`normal_multiplayer.py` holds the training loop and visualization functions for the multi-agent PPO experiment.
