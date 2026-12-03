# Empirical network classification

MATLAB R2024a code for the network classifications in Extended Data Fig. 1.

Download the datasets and place the files under `empirical_networks/data/`, keeping their original names.

- Village networks — copy the CSV files from the archive’s `Adjacency Matrices` folder into `data/Adjacency_Matrices/`. [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=hdl:1902.1/21538)
- Twitter networks — copy the `*.edges` files from `twitter.tar.gz` into `data/twitter/`. Use the same files for `twitter_ego` (with the central user) and `twitter_nonego` (without the central user). [Stanford SNAP](https://snap.stanford.edu/data/egonets-Twitter.html)
- Actor networks — extract the `IMDB-BINARY` dataset into `data/IMDB-BINARY/` so its `.txt` files are directly inside that folder. [TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/)

Keep `empirical_networks/` inside the repository so it can use the shared MATLAB functions in the parent folder. In MATLAB, open `empirical_networks/`. To test one actor network, run `run_empirical_networks('data', 'results', 'actor', 7)`. To classify all networks, run `run_empirical_networks()`. We recommend a distributed computing cluster for the full run. On Code Ocean, use `run_empirical_networks('/data', '/results')` if the datasets are mounted under `/data`.

The code saves one `.mat` file per analyzed network under `results/`. The `cate` field is 1 for strongly pro-social, 0 for weakly pro-social, and −1 for anti-social.
