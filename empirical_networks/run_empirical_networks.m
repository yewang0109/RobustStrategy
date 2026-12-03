function summary = run_empirical_networks(data_dir, results_dir, dataset, task_ids)
% Classify the Indian village, Twitter and IMDB-BINARY networks.
% run_empirical_networks() processes all four groups from data/ into results/.
% run_empirical_networks(data_dir, results_dir, 'actor', 7) processes IMDB graph 7.
base = fileparts(mfilename('fullpath'));
addpath(fileparts(base)); % Shared MATLAB functions in the repository root.
if nargin < 1 || isempty(data_dir), data_dir = fullfile(base, 'data'); end
if nargin < 2 || isempty(results_dir), results_dir = fullfile(base, 'results'); end
if nargin < 3 || isempty(dataset), dataset = 'all'; end
if nargin < 4, task_ids = []; end

groups = {'village_indian','twitter_nonego','twitter_ego','actor'};
dataset = validatestring(dataset, [{'all'}, groups]);
if ~strcmp(dataset, 'all'), groups = {dataset}; end
if ~isempty(task_ids)
    validateattributes(task_ids, {'numeric'}, {'vector','integer','positive','finite'});
end

% Counts summarize only the tasks processed in this call.
counts = zeros(numel(groups), 5);
for g = 1:numel(groups)
    group = groups{g};
    out_dir = fullfile(results_dir, group);
    switch group
        case 'village_indian'
            folder = fullfile(data_dir, 'Adjacency_Matrices');
            files = dir(fullfile(folder, '*.csv'));
            worker = @(id) empirical_village_india(folder, files(id).name, out_dir, id);
            n = numel(files);
        case {'twitter_nonego','twitter_ego'}
            folder = fullfile(data_dir, 'twitter');
            files = dir(fullfile(folder, '*.edges'));
            if strcmp(group, 'twitter_nonego')
                worker = @(id) twitter_nonego_network(folder, files(id).name, out_dir, id);
            else
                worker = @(id) twitter_ego_network(folder, files(id).name, out_dir, id);
            end
            n = numel(files);
        case 'actor'
            folder = fullfile(data_dir, 'IMDB-BINARY');
            indicator = readmatrix(fullfile(folder, 'IMDB-BINARY_graph_indicator.txt'), 'Delimiter', ',');
            labels = readmatrix(fullfile(folder, 'IMDB-BINARY_graph_labels.txt'), 'Delimiter', ',');
            edges = readmatrix(fullfile(folder, 'IMDB-BINARY_A.txt'), 'Delimiter', ',');
            worker = @(id) actor_network(indicator, labels, edges, out_dir, id);
            n = numel(labels);
    end
    if n == 0
        error('No input files or graphs found in %s. See README.md for the download layout.', folder);
    end
    if isempty(task_ids)
        ids = 1:n;
    else
        ids = unique(task_ids(:).', 'stable');
        if any(ids > n), error('Task IDs for %s must be between 1 and %d.', group, n); end
    end
    if ~isfolder(out_dir), mkdir(out_dir); end
    categories = nan(size(ids));
    saved = false(size(ids));
    for j = 1:numel(ids)
        category = worker(ids(j));
        if ~isempty(category)
            saved(j) = true;
            categories(j) = category;
        end
    end
    counts(g,:) = [sum(saved), sum(categories==1), sum(categories==0), ...
        sum(categories==-1), sum(saved & isnan(categories))];
end
summary = array2table(counts, 'VariableNames', ...
    {'Analyzed','StronglyProSocial','WeaklyProSocial','AntiSocial','Unclassified'}, ...
    'RowNames', groups);
end
